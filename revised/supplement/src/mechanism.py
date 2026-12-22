"""We compared paired decisions at the 5% false-positive rate budget.

We grouped all seeds for a prompt in each pooled z test. We compared readouts
on unmarked images and assessed processing order for both labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm

if __package__:
    from . import external as ex
else:
    import external as ex


ALPHA = .05
NOISE = ("noise_s003", "noise_s005", "noise_s008", "blurring+noise")
KEYS = ("rb15", "tr15", "rb50", "tr50")
BRIDGE = "noise+blurring"
# We subtracted the first rate from the second.
COMPARISONS = (
    ("order", "blurring+noise", BRIDGE),
    ("jpeg", BRIDGE, "noise+blurring+jpeg"),
)


def paired_test(diff):
    """We used a two-sided test of zero mean paired difference at fixed thresholds.

    We contrasted two or four changes within each prompt. We summed integer
    differences across seeds before division to preserve zeros and exact ties.
    """
    n_seeds, n_prompts = diff.shape
    per_prompt = diff.sum(axis=0)
    estimate = per_prompt.sum() / diff.size
    valid = bool(np.ptp(per_prompt) > 0)
    se = per_prompt.std(ddof=1) / (n_seeds * np.sqrt(n_prompts))
    z = estimate / se if valid else np.nan
    return {
        "alpha": ALPHA, "n_seeds": n_seeds, "n_prompt_clusters": n_prompts,
        "n_nonzero_clusters": int(np.count_nonzero(per_prompt)),
        "seeds_up": int((diff.sum(axis=1) > 0).sum()),
        "seeds_down": int((diff.sum(axis=1) < 0).sum()),
        "delta_pp": estimate * 100, "se_pp": 100*se,
        "pointwise_95_lo_pp": 100*(estimate-1.96*se) if valid else np.nan,
        "pointwise_95_hi_pp": 100*(estimate+1.96*se) if valid else np.nan,
        "valid": valid, "z": z,
        "p_two_sided": 2 * norm.sf(abs(z)) if valid else np.nan,
    }


def paired_rates(start, finish):
    diff = finish - start
    return {
        "baseline_rate": float(start.mean()), "comparison_rate": float(finish.mean()),
        "gain": int((diff > 0).sum()), "loss": int((diff < 0).sum()), **paired_test(diff)
    }


def holm_frame(rows, width):
    """We retained zero-variance comparisons in each Holm family."""
    ex.require(len(rows) == width, "Incomplete family of comparisons")
    frame = pd.DataFrame(rows)
    p = frame.p_two_sided.fillna(1.).to_numpy()
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(width, 0, -1)))
    frame["holm_family_size"] = width
    frame["p_holm"] = np.where(frame.valid, adj, np.nan)
    frame["reject_holm"] = frame.valid & (frame.p_holm <= .05)
    return frame


def read_probes(root, main, tree):
    path = root / "probe.csv"
    keys = ("seed", "prompt_id", "attack_id")
    p = ex.read_frame(path, keys, 3*1000*len(ex.CONDITIONS), scores=False)
    for key, levels in zip(keys, (range(3), range(1000), ex.CONDITIONS)):
        ex.domain(p, key, levels)
    for name in KEYS:
        ex.require(name in p and pd.api.types.is_numeric_dtype(p[name])
                   and not pd.api.types.is_bool_dtype(p[name])
                   and np.isfinite(p[name]).all() and (p[name] <= 0).all(),
                   f"Invalid {name} probe scores")
    if "label" in p:
        ex.domain(p, "label", [0])
    p = p.set_index(list(keys)).sort_index()
    for name, data in (("rb15", main), ("tr50", tree)):
        standard = data.xs(0, level="label").reindex(p.index)
        ex.require(np.array_equal(p[name].to_numpy(), standard.to_numpy()),
                   f"{name} differs from the original detector scores on the same images")
    return p


def probe_analysis(probes, cal, test):
    """We calibrated each of the four key-mask and depth combinations on the same images."""
    by_seed, changes, crossed = [], [], []
    grids = {a: {} for a in NOISE}
    for name in KEYS:
        values = probes[name].unstack("attack_id").loc[:, list(ex.CONDITIONS)]
        grid = values.to_numpy().reshape(3, 1000, len(ex.CONDITIONS))
        ref = grid[:, test, 0]
        tau = np.array([ex.m3(scores, ALPHA) for scores in grid[:, cal, 0]])
        before = (ref > tau[:, None]).astype(np.int64)
        for j, attack in enumerate(ex.CONDITIONS):
            score = grid[:, test, j]
            after = (score > tau[:, None]).astype(np.int64)
            for s in range(3):
                raw, base = score[s], ref[s]
                by_seed.append({
                    "probe": name, "seed": s, "attack_id": attack,
                    **ex.rate_stats(raw, base, tau[s], ALPHA, "fpr"),
                    "z_mean": raw.mean(), "z_variance": raw.var(ddof=1),
                    "delta_z_mean": (raw-base).mean(),
                    "delta_z_variance": raw.var(ddof=1) - base.var(ddof=1),
                    "ks_vs_none": ks_2samp(raw, base).statistic,
                })
            if attack in NOISE:
                grids[attack][name] = after - before
                changes.append({"probe": name, "attack_id": attack, **paired_rates(before, after)})
    for attack, d in grids.items():
        contrasts = {
            "depth_robin": d["rb50"] - d["rb15"],
            "depth_tree": d["tr50"] - d["tr15"],
            "key_at_15": d["tr15"] - d["rb15"],
            "key_at_50": d["tr50"] - d["rb50"],
        }
        contrasts["interaction"] = contrasts["depth_tree"] - contrasts["depth_robin"]
        for name, delta in contrasts.items():
            crossed.append({"contrast": name, "attack_id": attack, **paired_test(delta)})
    return {"probe_by_seed": pd.DataFrame(by_seed),
            "probe_changes": holm_frame(changes, 16),
            "probe_contrasts": holm_frame(crossed, 20)}


def bridge_analysis(main, bridge, cal, test):
    """We matched labels, source images and generation seeds across processing sequences."""
    tau = np.array([ex.m3(ex.matrix(main, s, cal, "none")[:, 0], ALPHA) for s in range(5)])
    attacks = ("blurring+noise", BRIDGE, "noise+blurring+jpeg")
    decisions = {}
    per_seed, pooled = [], []
    for attack in attacks:
        series = bridge if attack == BRIDGE else main
        raw = np.stack([ex.matrix(series, s, test, attack) for s in range(5)])
        decisions[attack] = (raw > tau[:, None, None]).astype(np.int64)
    for name, first, second in COMPARISONS:
        for label, metric in enumerate(("fpr", "tpr")):
            before, after = decisions[first][:, :, label], decisions[second][:, :, label]
            key = {"contrast": name, "baseline": first, "comparison": second, "metric": metric}
            pooled.append({**key, **paired_rates(before, after)})
            for s, (x, y) in enumerate(zip(before, after)):
                per_seed.append({
                    **key, "alpha": ALPHA, "seed": s, "tau": tau[s], "n": len(x),
                    "baseline_hits": int(x.sum()), "comparison_hits": int(y.sum()),
                    "baseline_rate": x.mean(), "comparison_rate": y.mean(),
                    "gain": int((y > x).sum()), "loss": int((x > y).sum()),
                    "delta_pp": 100 * (y-x).mean(),
                })
    return {"bridge_by_seed": pd.DataFrame(per_seed),
            "bridge_contrasts": holm_frame(pooled, 4)}


def run(root):
    files = ["plan.csv", "main.csv", "probe.csv", "bridge.csv", "tree.csv"]
    digests = {f: ex.sha((root / f).read_bytes()) for f in files}
    cal, test, _ = ex.read_plan(root)
    main = ex.scores_by_method(root, "main.csv", range(5), ex.CONDITIONS)
    tree = ex.scores_by_method(root, "tree.csv", range(3), ex.CONDITIONS)
    bridge = ex.scores_by_method(root, "bridge.csv", range(5), (BRIDGE,))
    ex.require((main <= 0).all() and (bridge <= 0).all(), "Expected negative-distance scores")
    probes = read_probes(root, main, tree)
    tables = {**probe_analysis(probes, cal, test), **bridge_analysis(main, bridge, cal, test)}
    artifacts = {name + ".csv": ex.csv_bytes(df) for name, df in tables.items()}
    ex.require(all(ex.sha((root / f).read_bytes()) == digest for f, digest in digests.items()),
               "Inputs changed during mechanism analysis")
    out = root / "results" / "mechanism"
    for filename, data in artifacts.items():
        ex.save(out / filename, data)
    ex.save(out / "summary.json", ex.json_bytes({
        "alpha": ALPHA, "test": "paired prompt-cluster z, two-sided; Holm within each family",
        "seed0_to_2_control_rb15_matches_main": True,
        "seed0_to_2_control_tr50_matches_tree": True,
        "analysis_sha256": ex.sha(Path(__file__).read_bytes()),
        "inputs_sha256": digests,
        "outputs_sha256": {name: ex.sha(data) for name, data in artifacts.items()},
        "rows": {k: len(v) for k, v in tables.items()},
        "untestable": {k: int((~v.valid).sum()) for k, v in tables.items() if "valid" in v},
    }))
    print("Verified complete diagnostic grids:", {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(parser.parse_args().root.resolve(strict=True))
