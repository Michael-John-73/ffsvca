"""We assess image-level watermark presence using WAM-MIT on the CPU.

We average the pixelwise mask probabilities and use WAM to mark the positive
images. We evaluate presence alone and use the existing model weights."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

if __package__:
    from . import external as ext
else:
    import external as ext

HOME = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("P3_DATA", HOME))
CKPT_HASH = "90ef232384e023bd63245eb0c131abd69d2afc7b8f17a71ccedceb542bf009e2"
CODE_HASH = "8f37e6df64ebe17460452155a7813208ef489f89a5d7277248495795bdd9c761"
CONDITIONS = ("none", "jpeg_q50", "noise_s003", "noise_s005", "noise_s008", "blurring+noise")
MESSAGE = np.random.default_rng(42).integers(0, 2, 32, dtype=np.int32)
BATCH = 4
THREADS = 4
STEP = 10
SCORE_FIELDS = [*ext.E9_KEYS, "score_z"]
check = ext.require


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_model(repo, weights):
    files = [*repo.glob("watermark_anything/**/*.py"), *repo.glob("configs/*.yaml"),
             repo / "checkpoints/params.json"]
    bundle = "".join(f.relative_to(repo).as_posix() + digest(f) for f in sorted(files))
    check(ext.sha(bundle.encode()) == CODE_HASH, "WAM source/configuration digest mismatch")
    check(digest(weights) == CKPT_HASH, "Expected the locally verified WAM-MIT checkpoint")


def stages():
    attacks = json.loads((HOME / "inputs/attacks.json").read_bytes())["attacks"]
    transform = {a["id"]: a["stages"] for a in attacks if a["id"] in CONDITIONS}
    check(list(transform["none"]) == [] and
          transform["jpeg_q50"] == [{"op": "jpeg", "quality": 50}] and
          all(transform[name] == [{"op": "noise", "sigma": std}]
              for name, std in zip(CONDITIONS[2:5], (.03, .05, .08))) and
          transform["blurring+noise"] == [{"op": "blurring", "sigma": 1.0},
                                         {"op": "noise", "sigma": .03}],
          "Unexpected WAM evaluation manifest")
    return transform


def apply(image, operations, pid):
    # We reproduce the seed-0 Pillow and NumPy transformations from engine.apply.
    # We keep the CPU comparison independent of the diffusion model.
    for step in operations:
        if step["op"] == "jpeg":
            data = io.BytesIO()
            image.save(data, format="JPEG", quality=step["quality"])
            image = Image.open(data).convert("RGB")
        elif step["op"] == "blurring":
            image = image.filter(ImageFilter.GaussianBlur(radius=step["sigma"]))
        elif step["op"] == "noise":
            rgb = np.asarray(image, dtype=np.float32)
            err = np.random.RandomState(10_000_000 + pid + 3).normal(0, step["sigma"], rgb.shape)*255
            image = Image.fromarray(np.clip(rgb + err, 0, 255).astype(np.uint8))
        else:
            raise ValueError(step["op"])
    return image


def build(repo, weights):
    verify_model(repo, weights)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    import torch
    torch.set_num_threads(THREADS)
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
    message = torch.from_numpy(MESSAGE[None]).long()
    transform = stages()

    @torch.inference_mode()
    def score_pair(data, pid):
        with Image.open(io.BytesIO(data)) as source:
            check(source.format == "JPEG" and source.size == (512,512), "Expected a 512x512 JPEG")
            clean = source.convert("RGB")
        encoded = model.embed(default_transform(clean)[None], message)["imgs_w"]
        check(bool(torch.isfinite(encoded).all()), "Non-finite WAM image")
        pixels = unnormalize_img(encoded[0]).mul(255).add(.5).clamp(0, 255).to(torch.uint8)
        marked = Image.fromarray(pixels.permute(1,2,0).contiguous().numpy())
        check(clean.tobytes() != marked.tobytes(), "Unchanged WAM positive")
        trials = [(name, label, image) for name in CONDITIONS
                  for label, image in enumerate((clean, marked))]
        records = []
        for start in range(0, len(trials), BATCH):
            batch = trials[start:start+BATCH]
            imgs = torch.stack([default_transform(apply(im, transform[name], pid))
                                for name, _, im in batch])
            mask = model.detect(imgs)["preds"][:,0]
            check(mask.shape == (len(batch), 256, 256) and bool(torch.isfinite(mask).all()),
                  "Invalid WAM mask logits")
            z = mask.sigmoid().mean(dim=(1,2), dtype=torch.float64)
            records.extend((0, pid, name, label, value)
                           for (name, label, _), value in zip(batch, z.tolist()))
        return records, ext.sha(marked.tobytes())

    return score_pair


def pilot(folder, repo, weights):
    fn = build(repo, weights)
    start = time.perf_counter()
    for pid in range(2):
        data = (folder / f"clean{pid}.jpg").read_bytes()
        result, marked = fn(data, pid)
        check(len(result) == 12 and all(0 <= r[-1] <= 1 for r in result), "Invalid pilot grid")
        print(f"CPU pilot only {pid}: 12 scores, marked pixels {marked[:16]}, "
              f"scores {ext.sha(ext.csv_bytes(pd.DataFrame(result)))[:16]}", flush=True)
    secs = time.perf_counter() - start
    print(f"2 pilot pairs in {secs:.2f}s, indicative 1000-pair time {secs*500/60:.1f} min. "
          "No estimates of FPR or TPR.")


def source(root):
    cal, test, _ = ext.read_plan(root)
    ids = np.array(sorted(range(1000), key=str))
    wanted = np.sort(ids[np.random.default_rng(42).permutation(1000)[:500]])
    check(np.array_equal(cal, wanted), "Unexpected prompt partition for seed 42.")
    plan = pd.read_csv(root / "plan.csv")
    check((plan.attack_seed == 10_000_000 + plan.seed*1_000_000 + plan.prompt_id).all(),
          "Unexpected v3 attack seed")
    sealed = json.loads((root / "sealed.json").read_bytes())
    seal = digest(root / "sealed.json")
    hashes = {k.replace("\\", "/"):v for k, v in sealed.items()}
    for name, file in (("run/plan.csv", root / "plan.csv"),
                       ("inputs/attacks.json", HOME / "inputs/attacks.json")):
        check(hashes.get(name) == digest(file), f"Changed v3 input {file}")
    check(sealed["generation_batch"] == STEP, "Generation block size mismatch")
    images = []
    for start in range(0, 1000, STEP):
        part = root / "parts/generation" / f"0_clean_{start:04}.json"
        record = json.loads(part.read_bytes())
        pids = list(range(start, start+STEP))
        check((record["seed"], record["kind"], record["seal"], record["ids"]) ==
              (0, "clean", seal, pids), f"Invalid clean generation block {start}")
        block = [digest(ext.image_path(root, i)) for i in pids]
        check(block == record["sha256"], f"Seed-0 JPEG changed at block {start}")
        images.extend(block)
    check(len(set(images)) == 1000, "Duplicate clean JPEGs")
    return cal, test, {
        "format": "PAPER3-v3-WAM-MIT", "seal": seal, "clean_jpeg_sha256": images,
        "code_sha256": digest(Path(__file__)), "external_sha256": digest(Path(ext.__file__)),
        "wam_mit_sha256": CKPT_HASH, "wam_sources_config_sha256": CODE_HASH,
        "python": platform.python_version(), "cpu": platform.processor(),
        "packages": {k: version(k) for k in ("torch", "torchvision", "timm", "numpy",
                     "pandas", "scipy", "Pillow", "omegaconf", "einops")},
        "conditions": list(CONDITIONS), "transforms": stages(), "negative_seed": 0,
        "split_seed": 42, "payload_seed": 42, "payload_bits": MESSAGE.tolist(),
        "message_design": "We embed one 32-bit message with WAM-MIT (scaling_w=2, scaling_i=1, "
                          "jnd_1_3_blue). We clip and round to RGB8 before processing.",
        "noise_design": "We share NumPy RandomState(10000003 + prompt_id) across labels.",
        "score": "We average the channel-zero sigmoid probabilities over pixels.",
        "backend": "CPU float32, float64 probability mean", "threads": THREADS, "batch": BATCH,
    }


def immutable(path, payload):
    if path.exists():
        check(path.read_bytes() == payload, f"Existing file differs: {path}")
    else:
        ext.save(path, payload)


def score(root, repo, weights, stamp):
    origin = ext.sha(ext.json_bytes(stamp))
    cache = root / "parts" / "learned"
    immutable(cache / "inputs.json", ext.json_bytes(stamp))
    records, marked = [], []
    fn = None
    for start in range(0, 1000, STEP):
        path = cache / f"{start:04}.json"
        ids = range(start, start+STEP)
        if not path.exists():
            if fn is None:
                fn = build(repo, weights)
            rows, hashes = [], []
            for pid in ids:
                jpeg = ext.image_path(root, pid).read_bytes()
                check(ext.sha(jpeg) == stamp["clean_jpeg_sha256"][pid], "Changed seed-0 JPEG")
                block, fingerprint = fn(jpeg, pid)
                rows.extend(block)
                hashes.append(fingerprint)
            payload = dict(origin=origin, rows=rows, marked=hashes)
            immutable(path, ext.json_bytes({**payload, "digest": ext.sha(ext.json_bytes(payload))}))
        part = json.loads(path.read_bytes())
        checksum = part.pop("digest")
        check(ext.sha(ext.json_bytes(part)) == checksum and part["origin"] == origin,
              f"Bad learned score block {start}")
        expected = [[0, i, attack, y] for i in ids for attack in CONDITIONS for y in (0,1)]
        check([r[:4] for r in part["rows"]] == expected and len(part["marked"]) == STEP and
              all(len(r) == 5 and 0 <= r[4] <= 1 for r in part["rows"]), "Invalid scores")
        records.extend(part["rows"])
        marked.extend(part["marked"])
        print(f"WAM-MIT CPU verified {start + STEP}/1000", flush=True)
        if (root.parent / "PAUSE").exists():
            raise SystemExit("Paused after a verified WAM block")
    check(len(set(marked)) == 1000 and source(root)[2] == stamp, "Duplicate mark or changed input")
    verify_model(repo, weights)
    blob = ext.csv_bytes(pd.DataFrame(records, columns=SCORE_FIELDS))
    immutable(root / "learned.csv", blob)
    immutable(root / "learned_meta.json", ext.json_bytes({
        "input": stamp, "csv_sha256": ext.sha(blob), "marked_rgb8_sha256": marked,
    }))


def summarize(scores, cal, test):
    neg = ext.matrix(scores, 0, cal, "none")[:,0]
    base = ext.matrix(scores, 0, test, "none")
    rows = []
    for alpha in ext.BUDGETS:
        tau = ext.m3(neg, alpha)
        for name in CONDITIONS:
            z = ext.matrix(scores, 0, test, name)
            for y, metric in enumerate(("fpr", "tpr")):
                rows.append({"detector": "WAM-MIT", "seed": 0, "attack_id": name,
                             "calibration_ties": int((neg == tau).sum()),
                             **ext.rate_stats(z[:,y], base[:,y], tau, alpha, metric)})
    report = pd.DataFrame(rows)
    check((report.k - report.none_k == report.gain - report.loss).all(), "Paired counts disagree")
    return report


def analyze(root, cal, test, stamp):
    manifest = root / "learned_meta.json"
    meta = json.loads(manifest.read_bytes())
    check(meta["input"] == stamp and meta["csv_sha256"] == digest(root / "learned.csv") and
          len(meta["marked_rgb8_sha256"]) == len(set(meta["marked_rgb8_sha256"])) == 1000,
          "WAM provenance or CSV mismatch")
    scores = ext.scores_by_method(root, "learned.csv", (0,), CONDITIONS)
    check(scores.between(0, 1).all(), "Out-of-range WAM probabilities")
    blob = ext.csv_bytes(summarize(scores, cal, test))
    dest = root / "results" / "learned"
    immutable(dest / "wam.csv", blob)
    immutable(dest / "summary.json", ext.json_bytes({
        "metadata_sha256": digest(manifest), "wam_csv_sha256": ext.sha(blob),
        "primary_alpha": 0.05, "budgets": list(ext.BUDGETS),
        "decision": "We calibrate M3 on 500 unmodified negatives and count z > tau as positive.",
        "scope": "We assess presence on 500 held-out WAM pairs for one seed "
                 "and report pointwise Wilson intervals.",
        "delta_none": "We subtract the unmodified rates on the same test prompts.",
    }))
    print(f"WAM-MIT: {len(scores)} verified scores. Wrote {dest / 'wam.csv'}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--root", type=Path, help="Sealed v3 run directory")
    target.add_argument("--pilot", type=Path, help="Directory with pilot clean0.jpg and clean1.jpg")
    parser.add_argument("--score", action="store_true", help="WAM scoring with resumption")
    parser.add_argument("--repo", type=Path, default=DATA / "third_party/watermark-anything")
    parser.add_argument("--weights", type=Path, default=DATA / "models/watermark-anything/wam_mit.pth")
    args = parser.parse_args()
    if args.pilot:
        check(not args.score, "Pilot does not write any scores")
        pilot(args.pilot.resolve(strict=True), args.repo.resolve(), args.weights.resolve())
    else:
        run = args.root.resolve(strict=True)
        cal_ids, test_ids, info = source(run)
        if args.score:
            score(run, args.repo.resolve(), args.weights.resolve(), info)
        analyze(run, cal_ids, test_ids, info)
