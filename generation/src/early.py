"""We compute seed-0 control rates for photographs and transform-domain marks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

if __package__:
    from . import external as ex
else:
    import external as ex


ALPHA = 0.05
NOISE = ("noise_s003", "noise_s005", "noise_s008", "blurring+noise")


def fixed_ids(root):
    # We sort the unpadded prompt IDs lexicographically, as in generate.plan().
    perm = np.random.default_rng(42).permutation(1000)
    ids = np.array(sorted(range(1000), key=str))
    cal, test = np.sort(ids[perm[:500]]), np.sort(ids[perm[500:]])
    if (root / "plan.csv").is_file():
        actual_cal, actual_test, _ = ex.read_plan(root)
        ex.require(np.array_equal(actual_cal, cal) and np.array_equal(actual_test, test),
                   "Seed-0 split differs from the fixed v3 prompt partition")
    return cal, test


def adjust_holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def paired_p(gain, loss):
    # We assign equal probability to the two discordant outcomes under the paired null.
    if gain + loss == 0:
        return 1.0
    return binomtest(gain, gain + loss, p=0.5, alternative="two-sided").pvalue


def evaluate_e7(root, cal, test):
    neg = ex.read_frame(root / "s0_clean.csv", ex.E9_KEYS, 1000)
    for key, levels in zip(ex.E9_KEYS, ((0,), range(1000), ("none",), (0,))):
        ex.domain(neg, key, levels)
    if "latent_seed" in neg:
        ex.require((neg.latent_seed == 100_000_000 + neg.prompt_id).all(), "Wrong seed-0 mapping")
    if "split" in neg:
        ex.require((neg.split == np.where(neg.prompt_id.isin(cal), "cal", "test")).all(),
                   "Wrong seed-0 split")
    vec = neg.set_index("prompt_id").score_z
    tau = ex.m3(vec.loc[cal].to_numpy(), ALPHA)
    photo = ex.read_frame(root / "coco.csv", ("image_id", "attack_id"), 1000*len(ex.COCO))
    ex.domain(photo, "attack_id", ex.COCO)
    ex.require(photo.image_id.nunique() == 1000, "Each condition needs the same 1,000 COCO IDs")
    if (root / "coco_plan.csv").is_file():
        ids = pd.read_csv(root / "coco_plan.csv").image_id
        ex.require(len(ids) == 1000 and set(ids) == set(photo.image_id), "COCO sample changed")
    ex.require((neg.score_z <= 0).all() and (photo.score_z <= 0).all(), "Expected negative distances")
    mat = photo.pivot(index="image_id", columns="attack_id", values="score_z")
    control = mat["none"].to_numpy()
    rows = []
    for attack in ex.COCO:
        row = ex.rate_stats(mat[attack].to_numpy(), control, tau, ALPHA, "fpr")
        rows.append({"attack_id": attack, **row})
    frame = pd.DataFrame(rows).set_index("attack_id")
    raw = [paired_p(int(frame.at[a, "gain"]), int(frame.at[a, "loss"])) for a in NOISE]
    frame.loc[list(NOISE), "p_mcnemar_two_sided"] = raw
    frame.loc[list(NOISE), "p_holm_four"] = adjust_holm(raw)
    meta = dict(calibration_n=500, order_statistic=476, alpha=ALPHA, threshold=float(tau),
                seed=0, synthetic_test_n=len(test), synthetic_test_fp=int((vec.loc[test] > tau).sum()),
                comparison="Two-sided exact McNemar vs none for the same photographs.",
                holm_family=list(NOISE))
    return frame.reset_index(), meta


def validate_e9(root):
    stamp = json.loads((root / "e9_meta.json").read_text(encoding="utf8"))
    ex.require(stamp.get("format") == "PAPER3-v3-E9" and stamp.get("conditions") == list(ex.DWT),
               "Unexpected E9 design")
    ex.require(stamp.get("key_seed") == 0 and stamp.get("key_bits") == 64
               and stamp.get("key_sha256_uint8") == ex.sha(ex.bit_key().astype("uint8").tobytes()),
               "E9 bit key differs from v3")
    ex.require(stamp.get("csv_sha256") == ex.sha((root / "e9.csv").read_bytes()),
               "E9 CSV digest mismatch")
    hashes = stamp.get("source_sha256_by_prompt", [])
    ex.require(len(hashes) == 1000 and len(set(hashes)) == 1000
               and all(isinstance(h, str) and len(h) == 64
                       and set(h) <= set("0123456789abcdef") for h in hashes), "Invalid E9 image IDs")
    plan = root / "plan.csv"
    if plan.is_file():
        ex.require(stamp.get("plan_sha256") == ex.sha(plan.read_bytes()), "E9 plan digest mismatch")
    originals = ex.image_path(root, 0).parent.exists()
    if originals:
        ex.require(all(ex.sha(ex.image_path(root, pid).read_bytes()) == digest
                       for pid, digest in enumerate(hashes)), "E9 source image mismatch")
    ex.require(stamp.get("module_sha256") == ex.sha(Path(ex.__file__).read_bytes()),
               "E9 scoring module mismatch")
    return originals


def evaluate_e9(root, cal, test):
    originals = validate_e9(root)
    data = ex.scores_by_method(root, "e9.csv", (0,), ex.DWT)
    reference = ex.matrix(data, 0, cal, "none")[:, 0]
    tau = ex.m3(reference, ALPHA)
    clean = ex.matrix(data, 0, test, "none")
    rows = []
    for a in ex.DWT:
        scores = ex.matrix(data, 0, test, a)
        for y, metric in enumerate(("fpr", "tpr")):
            rows.append({"attack_id": a, **ex.rate_stats(scores[:, y], clean[:, y], tau, ALPHA, metric)})
    return pd.DataFrame(rows), dict(alpha=ALPHA, seed=0, calibration_n=500, order_statistic=476,
                                    threshold=float(tau), threshold_correct_bits=round(tau * 64),
                                    calibration_ties=int((reference == tau).sum()),
                                    source_jpegs_rechecked=originals)


def run(root, jobs):
    out = root / "results" / "early"
    for task in jobs:
        is_coco = task == "e7"
        files = ["s0_clean.csv", "coco.csv"] if is_coco else list(ex.E9_FILES)
        optional = ["plan.csv", "coco_plan.csv"] if is_coco else ["plan.csv"]
        files.extend(f for f in optional if (root / f).is_file())
        before = {f: ex.sha((root / f).read_bytes()) for f in files}
        cal, test = fixed_ids(root)
        evaluate = evaluate_e7 if is_coco else evaluate_e9
        data, meta = evaluate(root, cal, test)
        ex.require(before == {f: ex.sha((root / f).read_bytes()) for f in files},
                   "Input files changed during early aggregation")
        meta["input_sha256"] = before
        meta["analysis_sha256"] = ex.sha(Path(__file__).read_bytes())
        meta["partition"] = "seed 42, lexical string order, 500 calibration and 500 test IDs"
        outputs = {task+".csv": ex.csv_bytes(data)}
        meta["output_sha256"] = {name: ex.sha(blob) for name, blob in outputs.items()}
        for name, blob in outputs.items():
            ex.save(out / name, blob)
        ex.save(out / (task + ".json"), ex.json_bytes(meta))
        print(f"Verified {task}: {len(data)} rows -> {out / (task+'.csv')}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--e7-only", action="store_true")
    mode.add_argument("--e9-only", action="store_true")
    args = p.parse_args()
    run(args.root.resolve(strict=True), ["e7"] if args.e7_only else ["e9"] if args.e9_only else ["e7", "e9"])
