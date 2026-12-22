"""We score WAM-MIT and DWT-DCT-SVD on the same unmarked images for three seeds.

We recompute each embedding and compare the overlapping scores with the
seed-0 results. We save complete blocks of ten prompts for each method."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import struct
import sys
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

if __package__:
    from . import external as ex, learned
else:
    import external as ex
    import learned

HOME = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
STEP = 10
FIELDS = [*ex.E9_KEYS, "score_z"]
OVERLAP = {"wam": learned.CONDITIONS, "dwt": ("none", "jpeg_q50", "cropping")}
# We match the first three WAM batches to the six-condition comparison.
WAM_ORDER = (*learned.CONDITIONS, *(a for a in ex.CONDITIONS if a not in learned.CONDITIONS))
check, digest, immutable = ex.require, learned.digest, learned.immutable


def _read(path):
    return json.loads(path.read_bytes())


def image_file(root, seed, pid):
    return root / "images" / f"seed_{seed}" / "clean" / f"{pid:06d}.jpg"


def load_image(root, seed, pid, expected):
    raw = image_file(root, seed, pid).read_bytes()
    check(ex.sha(raw) == expected, f"Changed seed {seed}, prompt {pid} JPEG")
    with Image.open(io.BytesIO(raw)) as source:
        check(source.format == "JPEG" and source.size == (512, 512), "Expected a 512x512 JPEG")
        return source.convert("RGB")


def source_hashes(root, seal, seeds=SEEDS, smoke=0):
    """We compare the generated JPEGs with each prompt record."""
    sources = []
    for seed in seeds:
        images = []
        for start in range(0, 1000, STEP):
            path = root / "parts/generation" / f"{seed}_clean_{start:04}.json"
            check(path.is_file(), f"Seed {seed} not ready, missing {path.name}")
            record = _read(path)
            ids = list(range(start, start+STEP))
            hashes = record["sha256"]
            check((record["seal"], record["kind"], record["seed"], record["ids"]) ==
                  (seal, "clean", seed, ids) and len(hashes) == STEP,
                  f"Wrong generation record {path.name}")
            for pid, value in zip(ids, hashes):
                if not smoke or pid < smoke:
                    check(digest(image_file(root, seed, pid)) == value,
                          f"Bad source JPEG at seed {seed}, prompt {pid}")
            images.extend(hashes)
        sources.append(images)
    check(len({h for seed in sources for h in seed}) == 1000*len(seeds),
          "Duplicate clean JPEG source")
    return sources


def environment(root):
    """We match the interpreter and package versions from the current run."""
    env = _read(root/"runtime.json")
    packages = {p.metadata["Name"].lower().replace("_", "-"): p.version
                for p in metadata.distributions() if p.metadata["Name"]}
    lock = "# Python " + platform.python_version() + "\n"
    lock += "".join(f"{k}=={v}\n" for k, v in sorted(packages.items()))
    check((root/"requirements.lock").read_bytes() == lock.encode() and packages == env["packages"],
          "Package version or lock mismatch")
    check((sys.version, platform.platform()) == (env["python"], env["platform"]) and
          Path(sys.executable).resolve() == Path(env["executable"]).resolve(),
          "Unexpected Python interpreter or operating system")
    return {"python": sys.version, "processor": platform.processor(), "platform": env["platform"],
            "packages": packages, "runtime_sha256": digest(root/"runtime.json"),
            "lock_sha256": digest(root/"requirements.lock")}


def inputs(root, method, repo, weights, smoke=0):
    """We check the code, input hashes, prompt split and seed-0 scores."""
    sealed = {k.replace("\\", "/"): v for k, v in _read(root/"sealed.json").items()}
    seal = digest(root/"sealed.json")
    study = _read(root/"study.json")
    check(study["generation"] == seal and sealed["generation_batch"] == STEP,
          "Study and generation seals disagree")
    for key, path in (("inputs/attacks.json", HOME/"inputs/attacks.json"),
                      ("src/engine.py", HOME/"src/engine.py"),
                      ("run/plan.csv", root/"plan.csv"),
                      ("run/runtime.json", root/"runtime.json"),
                      ("run/requirements.lock", root/"requirements.lock")):
        check(sealed[key] == digest(path), f"Changed sealed file {key}")
    cal, _, _ = ex.read_plan(root)
    ids = np.array(sorted(range(1000), key=str))
    allocation = ids[np.random.default_rng(42).permutation(1000)[:500]]
    plan = pd.read_csv(root/"plan.csv")
    check(np.array_equal(cal, np.sort(allocation)) and
          (plan.attack_seed == 10_000_000 + plan.seed * 1_000_000 + plan.prompt_id).all(),
          "Unexpected v3 calibration or processing seed")
    specs = _read(HOME/"inputs/attacks.json")["attacks"]
    ops = {a["id"]: a["stages"] for a in specs}
    check(len(ops) == len(specs) == 17 and set(ops) == set(ex.CONDITIONS)
          and all(ops[k] == study["conditions"][k] for k in ex.CONDITIONS),
          "Processing conditions changed")
    env = environment(root)
    code = digest(Path(ex.__file__))
    check(code == study["code"]["external.py"], "Wrong external.py")
    images = source_hashes(root, seal, seeds=(0,) if smoke else SEEDS, smoke=smoke)
    file = "learned" if method == "wam" else "e9"
    refmeta = root/f"{file}_meta.json"
    meta = _read(refmeta)
    check(digest(root/f"{file}.csv") == meta["csv_sha256"], f"Changed {file}.csv reference")
    if method == "wam":
        learned.verify_model(repo, weights)
        original = meta["input"]
        check(original["format"] == "PAPER3-v3-WAM-MIT" and original["seal"] == seal and
              original["clean_jpeg_sha256"] == images[0] and original["external_sha256"] == code
              and original["code_sha256"] == digest(Path(learned.__file__)) and
              original["wam_mit_sha256"] == learned.CKPT_HASH and
              original["wam_sources_config_sha256"] == learned.CODE_HASH and
              original["payload_bits"] == learned.MESSAGE.tolist() and
              original["transforms"] == {a: ops[a] for a in learned.CONDITIONS} and
              original["cpu"] == env["processor"] and
              original["threads"] == learned.THREADS == 4 and original["batch"] == learned.BATCH == 4,
              "Incompatible WAM reference")
        marks = meta["marked_rgb8_sha256"]
        check(len(marks) == len(set(marks)) == 1000, "Invalid WAM image digests")
        config = {"model_sha256": learned.CKPT_HASH, "sources_sha256": learned.CODE_HASH,
                  "payload": learned.MESSAGE.tolist(), "score": original["score"],
                  "threads": 4, "batch": 4, "batch_order": list(WAM_ORDER),
                  "padding": "Repeat final tensor twice in last batch, discard both padded outputs"}
    else:
        original = meta
        check(meta["format"] == "PAPER3-v3-E9" and meta["module_sha256"] == code and
              meta["source_sha256_by_prompt"] == images[0] and
              meta["plan_sha256"] == sealed["run/plan.csv"] and meta["key_bits"] == 64 and
              meta["key_sha256_uint8"] == ex.sha(ex.bit_key().astype("uint8").tobytes()),
              "Incompatible DWT reference")
        package = Path(metadata.distribution("invisible-watermark").locate_file("imwatermark"))
        config = {"package": "invisible-watermark", "codec": "dwtDctSvd", "threads": 1,
                  "score": "64-bit key accuracy", "payload": ex.bit_key().tolist(),
                  "implementation": {p: digest(package / p)
                                     for p in ("__init__.py", "watermark.py", "dwtDctSvd.py")}}
        marks = None
    check(original["python"] == platform.python_version() and
          all(metadata.version(k) == v for k, v in original["packages"].items()),
          "Reference packages differ from current environment")
    scores = ex.scores_by_method(root, f"{file}.csv", (0,),
                                 learned.CONDITIONS if method == "wam" else ex.DWT)
    check(scores.between(0, 1).all(), "Out-of-range reference scores")
    stamp = {"format": "PAPER3-v3-matched-inputs", "seal": seal, "method": method,
             "study_sha256": digest(root/"study.json"), "plan_sha256": sealed["run/plan.csv"],
             "source_sha256_by_seed": images, "conditions": list(ex.CONDITIONS), "operations": ops,
             "code_sha256": digest(Path(__file__)), "engine_sha256": sealed["src/engine.py"],
             "learned_sha256": digest(Path(learned.__file__)), "external_sha256": code,
             "reference_csv_sha256": meta["csv_sha256"], "reference_meta_sha256": digest(refmeta),
             "environment": env, "configuration": config, "overlap": list(OVERLAP[method]),
             "device": "cpu", "step": STEP}
    return stamp, scores.to_dict(), marks


def apply(img, stages, seed):
    """We reproduce engine.apply on the CPU without loading the diffusion model."""
    import torch
    from torchvision import transforms
    for stage in stages:
        op = stage["op"]
        if op == "jpeg":
            b = io.BytesIO()
            img.save(b, format="JPEG", quality=stage["quality"])
            img = Image.open(b).convert("RGB")
        elif op == "rotation":
            img = transforms.functional.rotate(img, stage["degrees"])
        elif op == "cropping":
            torch.random.default_generator.manual_seed(seed)
            ratio = stage["ratio"]
            img = transforms.RandomResizedCrop(img.size, scale=(ratio, ratio),
                                               ratio=(ratio, ratio))(img)
        elif op == "blurring":
            img = img.filter(ImageFilter.GaussianBlur(radius=stage["sigma"]))
        elif op == "noise":
            x = np.asarray(img, dtype=np.float32)
            error = np.random.RandomState(seed + 3).normal(0, stage["sigma"], x.shape)*255
            img = Image.fromarray(np.clip(x + error, 0, 255).astype(np.uint8))
        else:
            raise ValueError(op)
    return img


def build_dwt():
    import torch
    import cv2
    from imwatermark import WatermarkDecoder, WatermarkEncoder
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    key = ex.bit_key()
    encoder = WatermarkEncoder()
    encoder.set_watermark("bits", key.tolist())
    decoder = WatermarkDecoder("bits", 64)

    def bgr(im):
        return np.asarray(im, dtype=np.uint8)[:, :, ::-1].copy()

    def score_pair(clean, seed, pid, ops):
        encoded = encoder.encode(bgr(clean), "dwtDctSvd")
        marked = Image.fromarray(encoded[:, :, ::-1].copy())
        check(clean.tobytes() != marked.tobytes(), "Unchanged DWT positive")
        values = {}
        for name in ex.CONDITIONS:
            for y, image in enumerate((clean, marked)):
                processed = apply(image, ops[name], 10_000_000 + 1_000_000*seed + pid)
                bits = np.asarray(decoder.decode(bgr(processed), "dwtDctSvd")).reshape(-1)
                check(bits.size == 64 and np.isin(bits, [0, 1]).all(), "Invalid DWT bit vector")
                values[name, y] = float(np.mean(bits == key))
        return values, ex.sha(marked.tobytes())

    return score_pair


def build_wam(repo, weights):
    learned.verify_model(repo, weights)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    import torch
    torch.set_num_threads(learned.THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.random.default_generator.manual_seed(42)
    from omegaconf import OmegaConf
    from watermark_anything.models import Wam, build_embedder, build_extractor
    from watermark_anything.augmentation.augmenter import Augmenter
    from watermark_anything.data.transforms import default_transform, normalize_img, unnormalize_img
    from watermark_anything.modules.jnd import JND
    for name, module in list(sys.modules.items()):
        if name.startswith("watermark_anything.") and getattr(module, "__file__", None):
            check(Path(module.__file__).resolve().is_relative_to(repo), "Unexpected WAM import")
    p = argparse.Namespace(**json.loads((repo / "checkpoints/params.json").read_bytes()))
    check((p.nbits, p.scaling_w, p.scaling_i, p.img_size, p.img_size_extractor, p.attenuation) ==
          (32, 2, 1, 256, 256, "jnd_1_3_blue"), "Unexpected WAM configuration")

    def cfg(file):
        return OmegaConf.load(str(repo / file))

    encoder = build_embedder(p.embedder_model, cfg(p.embedder_config)[p.embedder_model], p.nbits)
    dec = cfg(p.extractor_config)
    detector = build_extractor(dec.model, dec[p.extractor_model], p.img_size, p.nbits)
    augmenter = Augmenter(**cfg(p.augmentation_config))
    jnd = JND(**cfg(p.attenuation_config)[p.attenuation],
              preprocess=unnormalize_img, postprocess=normalize_img)
    model = Wam(encoder, detector, augmenter, jnd, p.scaling_w, p.scaling_i)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    check(all(t.device.type == "cpu" for t in (*model.parameters(), *model.buffers())), "CPU only")
    message = torch.from_numpy(learned.MESSAGE[None]).long()

    @torch.inference_mode()
    def score_pair(clean, seed, pid, ops):
        encoded = model.embed(default_transform(clean)[None], message)["imgs_w"]
        check(bool(torch.isfinite(encoded).all()), "Non-finite WAM image")
        pixels = unnormalize_img(encoded[0]).mul(255).add(.5).clamp(0, 255).to(torch.uint8)
        marked = Image.fromarray(pixels.permute(1, 2, 0).contiguous().numpy())
        check(clean.tobytes() != marked.tobytes(), "Unchanged WAM positive")
        trials = [(name, y, image) for name in WAM_ORDER
                  for y, image in enumerate((clean, marked))]
        values = {}
        for start in range(0, len(trials), learned.BATCH):
            batch = trials[start:start+learned.BATCH]
            tensors = [default_transform(apply(im, ops[name], 10_000_000 + 1_000_000*seed + pid))
                       for name, _, im in batch]
            tensors += [tensors[-1]] * (learned.BATCH - len(tensors))
            mask = model.detect(torch.stack(tensors))["preds"][:, 0]
            check(mask.shape == (learned.BATCH, 256, 256) and bool(torch.isfinite(mask).all()),
                  "Invalid WAM mask logits")
            z = mask.sigmoid().mean(dim=(1, 2), dtype=torch.float64)
            for (name, y, _), value in zip(batch, z[:len(batch)].tolist()):
                values[name, y] = value
        return values, ex.sha(marked.tobytes())

    return score_pair


def check_block(seed, ids, block, method, reference, marked0):
    expected = [[seed, pid, attack, y] for pid in ids for attack in ex.CONDITIONS for y in (0, 1)]
    check([r[:4] for r in block["rows"]] == expected, "Missing or misplaced CPU score")
    marks = block["marked"]
    check(len(marks) == len(ids) and len(set(marks)) == len(marks)
          and all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in marks),
          "Invalid or duplicate marked image")
    if seed == 0 and method == "wam":
        check(marks == [marked0[i] for i in ids], "WAM seed-0 marked pixels differ from reference")
    shared = 0
    for row in block["rows"]:
        check(len(row) == 5 and type(row[-1]) is float and 0 <= row[-1] <= 1, "Bad CPU score")
        if method == "dwt":
            check((row[-1]*64).is_integer(), "Invalid DWT grid")
        if seed == 0 and row[2] in OVERLAP[method]:
            old = reference[tuple(row[:4])]
            check(struct.pack("!d", old) == struct.pack("!d", row[-1]),
                  f"{method} seed-0 mismatch {row[:4]}: {old!r} vs {row[-1]!r}")
            shared += 1
    return shared


def compute(root, stamp, scorer, seed, ids):
    rows, marked = [], []
    for pid in ids:
        source = load_image(root, seed, pid, stamp["source_sha256_by_seed"][seed][pid])
        scores, mark = scorer(source, seed, pid, stamp["operations"])
        check(len(scores) == 34, "Expected 17 complete condition pairs")
        rows.extend([seed, pid, a, y, scores[a, y]] for a in ex.CONDITIONS for y in (0, 1))
        marked.append(mark)
    return {"rows": rows, "marked": marked}


def smoke_test(root, method, repo, weights, count):
    """We score all 17 conditions on a small subset without saving results."""
    check(1 <= count <= STEP, "Smoke count outside 1..10")
    stamp, ref, marks = inputs(root, method, repo, weights, count)
    scorer = build_wam(repo, weights) if method == "wam" else build_dwt()
    ids, t0 = list(range(count)), time.monotonic()
    block = compute(root, stamp, scorer, 0, ids)
    shared = check_block(0, ids, block, method, ref, marks)
    check(shared == count*2*len(OVERLAP[method]), "Incomplete shared conditions")
    print(f"READ ONLY: {method} {count} pairs, {len(block['rows'])} scores, "
          f"{shared} overlapping scores identical bit-for-bit, elapsed "
          f"{time.monotonic()-t0:.2f}s, block {ex.sha(ex.json_bytes(block))}", flush=True)


@contextmanager
def guard(folder, method):
    """We take a process lock for each method on Windows or POSIX."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (method+".guard")).open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def store_block(path, origin, block):
    payload = {"origin": origin, **block}
    immutable(path, ex.json_bytes({**payload, "digest": ex.sha(ex.json_bytes(payload))}))


def read_block(path, origin):
    part = _read(path)
    checksum = part.pop("digest")
    check(part["origin"] == origin and checksum == ex.sha(ex.json_bytes(part)),
          f"Stale or corrupted block {path.name}")
    return part


def pause_requested(root):
    return (root.parent/"PAUSE").exists() or (root/"matched/PAUSE").exists()


def aggregate(root, method, repo, weights, verify):
    stamp, ref, marks = inputs(root, method, repo, weights)
    stamp_bytes = ex.json_bytes(stamp)
    origin = ex.sha(stamp_bytes)
    out = root / "matched"
    cache = out / "parts" / method

    def result(path, data):
        if verify:
            check(path.is_file() and path.read_bytes() == data, f"Missing or stale {path.name}")
        else:
            immutable(path, data)

    result(cache/"inputs.json", stamp_bytes)
    rows, marked, block_digests = [], [], []
    shared, scorer = 0, None
    for seed in SEEDS:
        for start in range(0, 1000, STEP):
            path = cache / f"{seed}_{start:04}.json"
            ids = list(range(start, start+STEP))
            if not path.is_file():
                check(not verify, f"Missing {path.name}")
                if pause_requested(root):
                    raise SystemExit("Paused before CPU block")
                if scorer is None:
                    scorer = build_wam(repo, weights) if method == "wam" else build_dwt()
                block = compute(root, stamp, scorer, seed, ids)
                check_block(seed, ids, block, method, ref, marks)
                store_block(path, origin, block)
            part = read_block(path, origin)
            shared += check_block(seed, ids, part, method, ref, marks)
            rows.extend(part["rows"])
            marked.extend(part["marked"])
            block_digests.append(digest(path))
            if not verify:
                print(f"{method} CPU seed {seed}, {start+STEP}/1000, {len(rows)} scores, "
                      f"{shared} overlap matches", flush=True)
    check(len(rows) == 102000 and len(set(marked)) == 3000, "Missing or duplicate CPU images")
    check(shared == 2000*len(OVERLAP[method]), "Incomplete independent comparison")
    check(inputs(root, method, repo, weights)[0] == stamp, "Inputs changed during scoring")
    data = ex.csv_bytes(pd.DataFrame(rows, columns=FIELDS))
    result(out/f"{method}.csv", data)
    reread = ex.scores_by_method(out, f"{method}.csv", SEEDS, ex.CONDITIONS)
    shared_keys = [k for k in ref if k[2] in OVERLAP[method]]
    observed = reread.reindex(pd.MultiIndex.from_tuples(shared_keys)).to_numpy(dtype=np.float64)
    expected = np.array([ref[k] for k in shared_keys], dtype=np.float64)
    check(len(observed) == shared and observed.tobytes() == expected.tobytes(),
          "CSV round-trip mismatch on shared decisions")
    result(out/f"{method}_meta.json", ex.json_bytes({
        "format": "PAPER3-v3-matched", "method": method, "rows": len(rows), "input": stamp,
        "marked_rgb8_sha256": marked, "csv_sha256": ex.sha(data), "overlap_rows": shared,
        "bitwise_equal": True, "block_sha256": block_digests,
    }))
    print(f"Verified {method}: 3 seeds × 1,000 pairs × 17 conditions, "
          f"{shared} reference scores matched exactly.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=("wam", "dwt"))
    parser.add_argument("--repo", type=Path, default=learned.DATA/"third_party/watermark-anything")
    parser.add_argument("--weights", type=Path, default=learned.DATA/"models/watermark-anything/wam_mit.pth")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", type=int, choices=range(1, 11), help="Read-only seed-0 smoke check")
    mode.add_argument("--verify", action="store_true", help="Read-only check of all blocks and outputs")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    method, repo, weights = args.method, args.repo.resolve(), args.weights.resolve()
    if args.smoke:
        smoke_test(root, method, repo, weights, args.smoke)
    elif args.verify:
        aggregate(root, method, repo, weights, True)
    else:
        with guard(root/"matched", method):
            aggregate(root, method, repo, weights, False)


if __name__ == "__main__":
    main()
