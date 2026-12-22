"""We analyzed the stored photograph, regeneration and detector score grids."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, rankdata

BUDGETS = (0.05, 0.01, 0.10)
COCO = ("none", "jpeg_q50", "noise_s003", "noise_s005", "noise_s008", "blurring+noise")
DWT = ("none", "jpeg_q50", "cropping", "cropping_center75")
CONDITIONS = (
    "none", "jpeg_q30", "jpeg_q50", "jpeg_q70", "jpeg_q90", "blurring",
    "noise_s001", "noise_s003", "noise_s005", "noise_s008", "rotation", "cropping",
    "jpeg+cropping", "cropping+jpeg", "blurring+noise", "rotation+cropping+jpeg",
    "noise+blurring+jpeg",
)
STRENGTHS = (0.2, 0.3, 0.5)
N_BOOT = 2000
BOOT_SEED = 73081
E9_KEYS = ("seed", "prompt_id", "attack_id", "label")
E9_FILES = ("e9.csv", "e9_meta.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    """We wrote a temporary file before replacing the existing result atomically."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def csv_bytes(df):
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def json_bytes(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def read_frame(path, keys, expected, *, scores=True):
    # We preserved thresholds and ties by reading scores at round-trip precision.
    frame = pd.read_csv(path, float_precision="round_trip")
    columns = [*keys, "score_z"] if scores else list(keys)
    require(set(columns) <= set(frame.columns), f"{path.name}: missing v3 columns")
    require(len(frame) == expected and not frame[list(keys)].isna().any().any(),
            f"{path.name}: incomplete grid or missing identifiers")
    require(not frame.duplicated(list(keys)).any(), f"{path.name}: duplicate decisions")
    for key in set(keys).intersection(("seed", "prompt_id", "rep", "label")):
        require(pd.api.types.is_integer_dtype(frame[key]), f"{path.name}: invalid {key}")
    if scores:
        require(pd.api.types.is_numeric_dtype(frame.score_z) and not pd.api.types.is_bool_dtype(frame.score_z),
                f"{path.name}: non-numeric scores")
        require(np.isfinite(frame.score_z.to_numpy(dtype=float)).all(), f"{path.name}: invalid scores")
        frame["score_z"] = frame.score_z.astype(float)
    return frame


def domain(df, col, expected):
    require(set(df[col]) == set(expected), f"Unexpected {col} values or missing levels")


def read_plan(root):
    plan = read_frame(root / "plan.csv", ("seed", "prompt_id"), 5000, scores=False)
    require({"split", "latent_seed"} <= set(plan.columns), "Missing v3 allocation fields")
    domain(plan, "seed", range(5))
    domain(plan, "prompt_id", range(1000))
    domain(plan, "split", ("cal", "test"))
    require(pd.api.types.is_integer_dtype(plan.latent_seed) and (plan.latent_seed >= 0).all()
            and plan.latent_seed.nunique() == len(plan), "Initial latent seed reuse or invalid ID")
    require((plan.latent_seed == 100_000_000 + 1_000_000*plan.seed + plan.prompt_id).all(),
            "Plan does not use the v3 initial latent seed mapping")
    parts = plan.pivot(index="prompt_id", columns="seed", values="split").sort_index()
    require((parts.nunique(axis=1) == 1).all(), "Different prompt partitions across seeds")
    cal = parts.index[parts[0] == "cal"].to_numpy()
    test = parts.index[parts[0] == "test"].to_numpy()
    require(len(cal) == len(test) == 500, "Expected a 500/500 prompt partition")
    return cal, test, set(plan.latent_seed)


def scores_by_method(root, filename, seeds, conditions):
    df = read_frame(root / filename, E9_KEYS, len(seeds) * 1000 * 2 * len(conditions))
    for col, values in zip(E9_KEYS, (seeds, range(1000), conditions, (0, 1))):
        domain(df, col, values)
    if "latent_seed" in df:
        require((df.latent_seed == 100_000_000 + 1_000_000*df.seed + df.prompt_id).all(),
                f"{filename}: unexpected initial seed")
    if "split" in df:
        cal, _, _ = read_plan(root)
        require((df.split == np.where(df.prompt_id.isin(cal), "cal", "test")).all(),
                f"{filename}: split mismatch")
    if filename == "e9.csv":
        bits = df.score_z.to_numpy() * 64
        require(((bits >= 0) & (bits <= 64) & (bits == np.rint(bits))).all(),
                "E9 scores differ from 64-bit key accuracies")
    return df.set_index(list(E9_KEYS)).score_z.sort_index()


def matrix(series, seed, ids, attack):
    return series.loc[seed].xs(attack, level="attack_id").unstack("label").loc[ids, [0, 1]].to_numpy()


def m3(scores, budget):
    require(len(scores) == 500, "M3 requires exactly 500 calibration scores")
    # We used integer percentages for all three budgets.
    k = (501 * (100 - round(100 * budget)) + 99) // 100
    return np.sort(scores)[k - 1]


def wilson(hits, n):
    p = hits / n
    q = 1.96 ** 2 / n
    radius = np.sqrt(p * (1 - p) * q + q ** 2 / 4)
    return np.clip((p + q / 2 + np.array([-radius, radius])) / (1 + q), 0, 1)


def bit_key():
    return np.random.default_rng(0).integers(0, 2, size=64, dtype=np.int32)


def rate_stats(scores, baseline, tau, alpha, metric):
    hits = scores > tau
    ref = baseline > tau
    n, k = len(hits), int(hits.sum())
    lo, hi = wilson(k, n)
    return {
        "metric": metric, "alpha": alpha, "tau": float(tau),
        "n": n, "k": k, "rate": k / n, "wilson_lo": lo, "wilson_hi": hi,
        "ties": int((scores == tau).sum()),
        "none_k": int(ref.sum()), "none_rate": float(ref.mean()),
        "gain": int((hits & ~ref).sum()), "loss": int((~hits & ref).sum()),
        "delta_none": (k - int(ref.sum())) / n,
        "delta_budget": k/n - alpha if metric == "fpr" else None,
    }


def evaluate_coco(path, robin, cal):
    df = read_frame(path, ("image_id", "attack_id"), 1000 * len(COCO))
    domain(df, "attack_id", COCO)
    require(df.image_id.nunique() == 1000, "COCO requires the same 1,000 IDs per condition")
    images = df.pivot(index="image_id", columns="attack_id", values="score_z")
    reference = images["none"].to_numpy()
    thresholds = matrix(robin, 0, cal, "none")[:, 0]
    return pd.DataFrame([
        {"attack_id": attack, "seed": 0, "detector": "ROBIN",
         **rate_stats(images[attack].to_numpy(), reference, m3(thresholds, a), a, "fpr")}
        for a in BUDGETS for attack in COCO
    ])


def regeneration_grid(path, test, latent):
    keys = ("seed", "prompt_id", "label", "strength", "rep")
    frame = read_frame(path, keys, 3 * 200 * 2 * len(STRENGTHS) * 2)
    for col, levels in zip(keys, (range(3), test[:200], (0, 1), STRENGTHS, (0, 1))):
        domain(frame, col, levels)
    require("noise_seed" in frame and pd.api.types.is_integer_dtype(frame.noise_seed)
            and (frame.noise_seed >= 0).all() and frame.noise_seed.nunique() == len(frame)
            and not set(frame.noise_seed).intersection(latent),
            "Missing, reused or overlapping regeneration noise seeds")
    k = frame.strength.map(dict(zip(STRENGTHS, range(3))))
    expected = 200_000_000 + (((frame.seed*1000 + frame.prompt_id)*2 + frame.label)*3 + k)*2 + frame.rep
    require((frame.noise_seed == expected).all(), "Inconsistent regeneration noise seed assignment")
    return frame.sort_values(list(keys)).score_z.to_numpy().reshape(3, 200, 2, len(STRENGTHS), 2)


def cluster_interval(values, weights):
    # We kept one row per prompt across the repeated seeds and draws.
    means = weights @ values / len(values)
    return np.quantile(means, (0.025, 0.975), axis=0)


def evaluate_regen(path, robin, cal, test, latent):
    scores = regeneration_grid(path, test, latent)
    control = np.stack([matrix(robin, s, test[:200], "none") for s in range(3)])
    reference = np.stack([matrix(robin, s, cal, "none")[:, 0] for s in range(3)])
    rng = np.random.default_rng(BOOT_SEED)
    weights = rng.multinomial(200, np.full(200, 1/200), size=N_BOOT)
    summary = []
    for alpha in BUDGETS:
        thresholds = np.array([m3(sc, alpha) for sc in reference])
        base = control > thresholds[:, None, None]
        hits = scores > thresholds[:, None, None, None, None]
        for label, metric in enumerate(("fpr", "tpr")):
            for j, strength in enumerate(STRENGTHS):
                for s in (0, 1, 2, "all"):
                    idx = [0, 1, 2] if s == "all" else [s]
                    obs = hits[idx, :, label, j, :]
                    src = base[idx, :, label]
                    rate_i = obs.mean(axis=(0, 2))
                    none_i = src.mean(axis=0)
                    vals = np.column_stack((rate_i, none_i, rate_i - none_i))
                    lo, hi = cluster_interval(vals, weights)
                    summary.append({
                        "seed": s, "alpha": alpha, "metric": metric, "strength": strength,
                        "tau": thresholds[s] if s != "all" else None,
                        "n_prompt_clusters": len(rate_i), "n_source_images": src.size,
                        "n_draws": obs.size, "draw_hits": int(obs.sum()),
                        "rate": rate_i.mean(), "ci_lo": lo[0], "ci_hi": hi[0],
                        "none_hits": int(src.sum()), "none_rate": none_i.mean(),
                        "none_ci_lo": lo[1], "none_ci_hi": hi[1],
                        "delta_none": vals[:, 2].mean(),
                        "delta_ci_lo": lo[2], "delta_ci_hi": hi[2],
                        "rep0_rate": obs[:, :, 0].mean(), "rep1_rate": obs[:, :, 1].mean(),
                        "rep_disagreements": int((obs[:, :, 0] != obs[:, :, 1]).sum()),
                        "delta_budget": rate_i.mean() - alpha if label == 0 else None,
                    })
    return pd.DataFrame(summary)


def compare_detectors(robin, tree, dwt, cal, test):
    # We shared control images across detectors and used detector-specific keys for marked images.
    records, shifts = [], []
    for name, data, seeds, conditions in [
        ("ROBIN", robin, range(3), CONDITIONS),
        ("Tree-Ring", tree, range(3), CONDITIONS),
        ("DWT-DCT-SVD", dwt, (0,), DWT),
    ]:
        for seed in seeds:
            ref = matrix(data, seed, test, "none")
            calibration = matrix(data, seed, cal, "none")[:, 0]
            for attack in conditions:
                scores = matrix(data, seed, test, attack)
                # We averaged ranks for ties in AUC, including ties in bit accuracy.
                n = len(test)
                auc = (rankdata(scores.T.ravel())[n:].sum() - n*(n+1)/2)/(n*n)
                key = {"detector": name, "seed": seed, "attack_id": attack}
                for label, metric in enumerate(("fpr", "tpr")):
                    sc, base = scores[:, label], ref[:, label]
                    var, var0 = sc.var(ddof=1), base.var(ddof=1)
                    shifts.append({
                        **key, "metric": metric, "n": n, "z_mean": sc.mean(),
                        "z_variance": var, "delta_mean": (sc-base).mean(),
                        "delta_variance": var-var0, "ks_vs_none": ks_2samp(sc, base).statistic,
                        "auc": auc,
                    })
                    for alpha in BUDGETS:
                        tau = m3(calibration, alpha)
                        records.append({
                            **key, **rate_stats(sc, base, tau, alpha, metric),
                            "calibration_ties": int((calibration == tau).sum())
                        })
    results = pd.DataFrame(records)
    moments = pd.DataFrame(shifts)
    comp = results[results.detector != "DWT-DCT-SVD"]
    group = ["detector", "attack_id", "alpha", "metric"]
    averaged = (comp.assign(increased=comp.delta_none > 0, decreased=comp.delta_none < 0)
                .groupby(group, sort=False, as_index=False)
                .agg(n_seeds=("seed", "size"), rate=("rate", "mean"),
                     seed_sd=("rate", "std"), none_rate=("none_rate", "mean"),
                     delta_none=("delta_none", "mean"), seeds_up=("increased", "sum"),
                     seeds_down=("decreased", "sum")))
    paired = comp.pivot(index=["seed", "attack_id", "alpha", "metric"],
                        columns="detector", values="delta_none")
    paired.columns = ["robin_delta", "tree_delta"]
    paired = paired.reset_index()
    paired["robin_up_tree_down"] = (paired.robin_delta > 0) & (paired.tree_delta < 0)
    paired["robin_down_tree_up"] = (paired.robin_delta < 0) & (paired.tree_delta > 0)
    return {
        "e9": results[results.detector == "DWT-DCT-SVD"],
        "e10": comp, "e10_means": averaged, "e10_paired": paired,
        "test_score_shifts": moments,
    }
