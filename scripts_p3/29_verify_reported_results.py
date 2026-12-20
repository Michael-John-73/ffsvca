"""Read-only regression checks for the published ROBIN score release.

Run from the repository root with Python, NumPy, pandas and SciPy. These
checks recompute the reported statistics without importing the analysis
scripts. They do not generate images or validate the original scoring run.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


# Budget percentage, one-based M3 rank, inclusive count and ties in 2,000 splits.
CASES = [(1, 496, 223, 60), (5, 476, 50, 6), (10, 451, 314, 27)]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, reference, message):
    np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12,
                               equal_nan=False, err_msg=message)


def read_scores(root):
    df = pd.read_csv(root / "scores/scores_raw.csv")
    keys = ["attack_id", "label", "seed", "prompt_id"]
    names = sorted(df.attack_id.unique())
    check(len(names) == 17 and len(df) == 170000 and not df.duplicated(keys).any()
          and set(df.label) == {0, 1} and set(df.seed) == set(range(5))
          and set(df.prompt_id) == set(range(1000)), "Incomplete score grid")
    close(df.score_z, -df.distance, "Score sign")
    raw = df.sort_values(keys).score_z.to_numpy().reshape(17, 2, 5, 1000)
    parts = []
    for part in ("cal", "test"):
        rows = pd.read_csv(root / f"splits/{part}_clean.csv")
        ids = np.unique(rows.prompt_id)
        check(len(ids) == 500 and set(rows.seed) == set(range(5))
              and all(np.array_equal(np.unique(g.prompt_id), ids)
                      for _, g in rows.groupby("seed")), "Partition differs by seed")
        parts.append(ids)
    cal, test = parts
    check(np.array_equal(np.sort(np.r_[cal, test]), np.arange(1000)), "Partition overlap")
    kc, kt = (np.arange(5)[:, None] + p for p in parts)
    close([np.union1d(kc, kt).size, np.intersect1d(kc, kt).size, np.isin(kt, kc).sum()],
          [1004, 938, 2314], "Initial seed argument reuse")
    return names, raw, cal, test, kt


def compare_rates(root, names, raw, cal, test, tau):
    neg, pos = raw[names.index("none")][:, :, cal]

    def youden(a, b):
        scores = np.r_[a, b]
        order = np.argsort(-scores)
        steps = np.where(order >= len(a), 1, -1)
        return scores[order[np.argmax(steps.cumsum())]]

    cutoffs = {"M1": (neg.mean(1) + pos.mean(1)) / 2,
               "M2": np.array([youden(a, b) for a, b in zip(neg, pos)]), "M3": tau}
    e2 = pd.read_csv(root / "metrics/e2_fpr_drift.csv")
    for method, thresholds in cutoffs.items():
        rates = (raw[:, :, :, test] > thresholds[:, None]).mean(axis=3)
        data = e2[(e2.method == method) & (e2.alpha == .05)]
        for seed in [*range(5), "all"]:
            rows = data[data.gen_seed == str(seed)].set_index("attack_id").loc[names]
            expect = rates.mean(2) if seed == "all" else rates[:, :, seed]
            close(rows[["empirical_fpr", "empirical_tpr"]], expect, f"{method} seed {seed}")
    summary = pd.read_csv(root / "metrics/operating_range_summary.csv")
    row = summary[(summary.alpha == .05) & (summary.method == "M3")].iloc[0]
    counts = (raw[:, 0, :, :][:, :, test] > tau[:, None]).sum(2)
    close([row.n_attacks, row.n_safe, row.n_conditions, row.n_conditions_within_budget],
          [counts.size, (counts <= 25).sum(), len(counts), (counts.sum(1) <= 125).sum()],
          "Condition and seed denominators")
    check((counts > 25).sum() == 18 and (counts.sum(1) > 125).sum() == 4, "5% exceedances")
    print("Verified M1/M2/M3 rates at 5%, 18/85 seed exceedances and 4/17 mean exceedances.")


def verify_resplits(root, names, nw, observed):
    ref = pd.read_csv(root / "metrics/s1_e2_resplit.csv")
    log = (root / "metrics/s1_split_check.txt").read_text(encoding="utf-8")
    none = names.index("none")
    rng = np.random.default_rng(12345)
    totals = np.empty((3, 1000, 17), dtype=int)
    unmodified = np.empty((3, 2000), dtype=int)
    for b in range(2000):
        split = rng.permutation(1000)
        ordered = np.sort(nw[none][:, split[:500]], axis=1)
        scores = nw[:, :, split[500:]] if b < 1000 else nw[none][:, split[500:]]
        for j, (_, rank, _, _) in enumerate(CASES):
            hits = (scores > ordered[:, rank - 1, None]).sum(axis=(-1, -2))
            if b < 1000:
                totals[j, b] = hits
                unmodified[j, b] = hits[none]
            else:
                unmodified[j, b] = hits
    for j, (pct, _, le, ties) in enumerate(CASES):
        x = observed[j].sum((1, 2))
        draws = totals[j]
        rows = ref[ref.alpha == pct / 100].set_index("attack_id").loc[names]
        close(rows.resplit_count_le_obs, (draws <= x).sum(0), "Inclusive re-split counts")
        close(rows.resplit_count_eq_obs, (draws == x).sum(0), "Re-split ties")
        above = (draws > pct * 25).sum(0)
        close(rows.resplit_count_mean_gt_alpha, above, "Strict budget exceedance")
        close(rows.resplit_p_mean_gt_alpha, above / len(draws), "Exceedance frequency")
        close([(unmodified[j] <= x[none]).sum(), (unmodified[j] == x[none]).sum()],
              [le, ties], "Unmodified re-splits")
        check(f"({x[none]}/2500) at inclusive percentile {le/20:.2f}% "
              f"(<= observed: {le}/2000, ties: {ties})" in log, "Re-split log mismatch")
    print("Verified 2,000 unmodified and 1,000 all-condition re-splits.")


def holm(p):
    order = np.argsort(p)
    ordered = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(ordered[np.argsort(order)], 1.0)


def verify_tests(root, names, observed, latent):
    rng = np.random.default_rng(0)
    for (pct, _, _, _), fp in zip(CASES, observed):
        alpha = pct / 100
        results = pd.read_csv(root / f"metrics/pooled_cluster_test_alpha{alpha}.csv")
        rows = results.set_index("condition").loc[names]
        counts = fp.sum((1, 2))
        p = counts / 2500
        close(rows.X, counts, "Pooled counts")
        close(rows.fpr_pooled, p, "Pooled FPR")
        residual = fp - p[:, None, None]
        # Cluster sums use separate finite-group corrections for both margins
        # and their singleton intersections. All thresholds remain fixed.
        prompt = residual.sum(1).var(axis=1, ddof=1) * 500
        _, groups = np.unique(latent.ravel(), return_inverse=True)
        sums = np.array([np.bincount(groups, weights=r.ravel()) for r in residual])
        initial = sums.var(axis=1, ddof=1) * sums.shape[1]
        intersection = residual.var(axis=(1, 2), ddof=1) * 2500
        se2 = np.sqrt(prompt + initial - intersection) / 2500
        close(rows.se_two_way, se2, "Two-way standard errors")
        close(rows.deff, prompt / (2500 * p * (1 - p)), "Design effects")
        boot = []
        for name, x, hits in zip(names, counts, fp.sum(1)):
            tail = ties = 0
            for _ in range(10):
                sample = rng.choice(hits, size=(2000, 500), replace=True)
                diff = sample.sum(1) + 25 * pct - 2 * x
                tail += int((diff >= 0).sum())
                ties += int((diff == 0).sum())
            if pct == 5 and name == "blurring+noise":
                check((tail, ties) == (136, 16), "Inclusive bootstrap boundary")
            boot.append(tail / 20000)
        tests = {"cluster_z": norm.sf((p - alpha) * 2500 / np.sqrt(prompt)),
                 "cluster_boot": np.array(boot), "two_way_z": norm.sf((p - alpha) / se2)}
        rejected = []
        for key, values in tests.items():
            adj = holm(values)
            close(rows[f"p_{key}"], values, key)
            close(rows[f"p_{key}_holm_adj"], adj, f"Adjusted {key}")
            check(np.array_equal(rows[f"holm_{key}"], adj <= .05), f"Decisions {key}")
            rejected.append(int((adj <= .05).sum()))
        check(rejected == ([3, 2, 2] if pct == 10 else [0, 0, 0]), "Rejection counts")
        print(f"{pct}% budget: Holm rejections (prompt z, bootstrap, two-way z) {rejected}")


def verify_external(root, test, threshold):
    coco = pd.read_csv(root / "scores/coco_real_scores.csv")
    counts = (coco.pivot(index="image_id", columns="attack_id", values="score_z")
              [["none", "jpeg_q50"]])
    check(counts.shape == (1000, 2) and counts.notna().all().all(), "COCO pairs")
    hits = (counts > threshold).sum()
    close(hits, [8, 5], "COCO hits")
    data = pd.read_csv(root / "metrics/e7_coco_real_fpr.csv")
    rows = data[data.alpha == .05].set_index("attack_id").loc[hits.index]
    close(rows.empirical_fpr, hits / 1000, "COCO FPR")
    regen = pd.read_csv(root / "scores/regen_scores.csv")
    scores = regen[regen.image_id.isin(test)].pivot(
        index="image_id", columns=["source_label", "strength"], values="score_z")
    check(scores.shape == (94, 6) and scores.notna().all().all(), "E8 held-out pairs")
    hits = (scores > threshold).sum().unstack(0).loc[[.2, .3, .5], ["clean", "watermarked"]]
    close(hits, [[7, 85], [8, 74], [9, 34]], "E8 detections")
    for path in ["metrics/e8_adaptive_regen_test_sources.csv",
                 "tables/table6_adaptive_regen_alpha0.05.csv"]:
        data = pd.read_csv(root / path)
        rows = data[(data.alpha == .05) & (data.subset == "test_half")].sort_values("strength")
        close(rows.strength, hits.index, "E8 strengths")
        close(rows[["k_clean", "k_wm"]], hits, "E8 counts")
        close(rows[["fpr", "tpr"]], hits / 94, "E8 rates")
    print("Verified COCO counts and the 94 held-out regeneration pairs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs_p3"))
    root = parser.parse_args().root
    names, raw, cal, test, latent = read_scores(root)
    nw = raw[:, 0]
    ordered = np.sort(nw[names.index("none")][:, cal], axis=1)
    thresholds = [ordered[:, rank - 1] for _, rank, _, _ in CASES]
    observed = [nw[:, :, test] > tau[:, None] for tau in thresholds]
    compare_rates(root, names, raw, cal, test, thresholds[1])
    verify_external(root, test, thresholds[1][0])
    verify_resplits(root, names, nw, observed)
    verify_tests(root, names, observed, latent)
    print("All stored-score checks passed.")


if __name__ == "__main__":
    main()
