"""
scripts_p3/19_s1_split_check.py

We compare M3's FPR on unmodified images for the stored prompt partition
(split_seed=42) with the reference value 1 - k/(n+1) and with the distribution
of the five-seed mean over shared random 50/50 partitions. The reference model
uses independent seeds. We also report the observed cross-seed correlations.

We compute inclusive percentile ranks from total false-positive counts. Every
seed has the same test size in each partition, so comparing totals is equivalent
to comparing the seed means and includes all exact ties.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ALPHAS = (0.01, 0.05, 0.10)


def m3_rank(n: int, alpha: float) -> int:
    """Exact ceil((n + 1) * (1 - alpha)) for the specified decimal budget."""
    return n + 1 - int((n + 1) * Fraction(str(alpha)))


def fp_count(cal: np.ndarray, test: np.ndarray, k: int) -> int:
    tau = np.inf if k > len(cal) else np.sort(cal)[k - 1]
    return int(np.count_nonzero(test > tau))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("sd21_results/outputs_p3"))
    ap.add_argument("--resplits", type=int, default=2000)
    ap.add_argument("--rng_seed", type=int, default=12345)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.resplits < 1:
        ap.error("--resplits must be positive")
    out = args.out or args.root / "metrics" / "s1_split_check.txt"
    lines: list[str] = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    raw = pd.read_csv(args.root / "scores" / "scores_raw.csv", dtype={"prompt_id": str})
    nw = raw[(raw.label == 0) & (raw.attack_id == "none")].copy()
    nw["pid"] = nw.prompt_id.astype(int)
    cal = pd.read_csv(args.root / "splits" / "cal_clean.csv")
    test = pd.read_csv(args.root / "splits" / "test_clean.csv")
    cal, test = cal[cal.attack_id == "none"], test[test.attack_id == "none"]
    seeds = sorted(nw.seed.unique())

    log("== A. Partition identity across seeds")
    cal_sets = {s: frozenset(cal[cal.seed == s].prompt_id.astype(int)) for s in seeds}
    same = len(set(cal_sets.values())) == 1
    log(f"cal prompt sets identical across seeds: {same}; |cal|={len(cal_sets[seeds[0]])}")

    log("\n== B. Reproduced M3 FPR on none (stored split_seed=42)")
    n = len(cal_sets[seeds[0]])
    m = nw.pid.nunique() - n
    if not same or n != nw.pid.nunique() // 2 or not n:
        raise ValueError("Expected one shared 50/50 calibration partition.")
    test_ids = set(nw.pid) - cal_sets[seeds[0]]
    ranks = {a: m3_rank(n, a) for a in ALPHAS}
    obs_counts = {a: [] for a in ALPHAS}
    for s in seeds:
        c = cal[cal.seed == s].score_z.to_numpy()
        t = test[test.seed == s].score_z.to_numpy()
        if len(c) != n or len(t) != m or set(test[test.seed == s].prompt_id.astype(int)) != test_ids:
            raise ValueError(f"Unexpected calibration or test partition for seed {s}.")
        if not np.isfinite(c).all() or not np.isfinite(t).all():
            raise ValueError(f"Non-finite scores for seed {s}.")
        for a in ALPHAS:
            obs_counts[a].append(fp_count(c, t, ranks[a]))
        row = [obs_counts[a][-1] / m for a in ALPHAS]
        log(f"seed {s}: n={n} m={m} FPR@.01={row[0]:.4f} @.05={row[1]:.4f} @.10={row[2]:.4f}")
    uniq = nw.groupby("seed").score_z.nunique().min()
    log(f"min unique scores per seed (ties check): {uniq} of {n + m}")

    log("\n== C. Expected value under exchangeability (independent seeds)")
    S = len(seeds)
    for a in ALPHAS:
        k = ranks[a]
        a_, b_ = n - k + 1, k
        mu = a_ / (n + 1)
        var_r = a_ * b_ / ((a_ + b_) ** 2 * (a_ + b_ + 1))
        # law of total variance: Var(r) + E[r(1-r)]/m
        sd_seed = sqrt(var_r + (mu * (1 - mu) - var_r) / m)
        mean_obs = sum(obs_counts[a]) / (m * S)
        sd_obs = float(np.std(obs_counts[a], ddof=1)) / m
        z = (mean_obs - mu) / (sd_seed / sqrt(S))
        log(f"alpha={a}: k={k} E[FPR]={mu:.5f} sd/seed={sd_seed:.5f} | "
            f"obs mean={mean_obs:.5f} obs sd={sd_obs:.5f} | z(mean)={z:+.2f} | "
            f"sd ratio obs/theory={sd_obs / sd_seed:.2f}")

    log(f"\n== D. Re-split distribution ({args.resplits} shared random partitions)")
    rng = np.random.default_rng(args.rng_seed)
    pids = np.array(sorted(nw.pid.unique()))
    by_seed = {s: nw[nw.seed == s].set_index("pid").score_z.reindex(pids).to_numpy() for s in seeds}
    if any(not np.isfinite(v).all() for v in by_seed.values()):
        raise ValueError("Each prompt must have one finite unmodified score per seed.")
    counts = {a: np.empty((args.resplits, S), dtype=np.int64) for a in ALPHAS}
    for r in range(args.resplits):
        perm = rng.permutation(len(pids))
        ci, ti = perm[:n], perm[n:]
        for a in ALPHAS:
            counts[a][r] = [fp_count(by_seed[s][ci], by_seed[s][ti], ranks[a]) for s in seeds]
    for a in ALPHAS:
        observed = sum(obs_counts[a])
        totals = counts[a].sum(axis=1)
        inclusive = int(np.count_nonzero(totals <= observed))
        ties = int(np.count_nonzero(totals == observed))
        pct = 100 * inclusive / args.resplits
        means = totals / (m * S)
        log(f"alpha={a}: re-split mean of {S}-seed mean={means.mean():.5f} "
            f"(2.5-97.5%: {np.percentile(means, 2.5):.5f}-{np.percentile(means, 97.5):.5f}) | "
            f"per-seed re-split sd={np.std(counts[a], ddof=1) / m:.5f} | "
            f"split_seed=42 value={observed / (m * S):.5f} ({observed}/{m * S}) "
            f"at inclusive percentile {pct:.2f}% (<= observed: {inclusive}/{args.resplits}, ties: {ties})")

    log("\n== E. Cross-seed dependence of non-watermarked none scores (same prompt)")
    mat = np.vstack([by_seed[s] for s in seeds])
    rs = [np.corrcoef(mat[i], mat[j])[0, 1] for i, j in combinations(range(S), 2)]
    log(f"Pearson r across seed pairs: mean={np.mean(rs):.3f} min={np.min(rs):.3f} max={np.max(rs):.3f}")
    grand = mat.mean()
    msb = S * np.sum((mat.mean(axis=0) - grand) ** 2) / (mat.shape[1] - 1)
    msw = np.sum((mat - mat.mean(axis=0)) ** 2) / (mat.shape[1] * (S - 1))
    icc = (msb - msw) / (msb + (S - 1) * msw)
    log(f"ICC(1) of prompt effect: {icc:.3f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
