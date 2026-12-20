"""
scripts_p3/20_s1_e2_resplit.py

We draw shared 50/50 prompt partitions for the stored non-watermarked scores.
For each seed we calibrate the M3 threshold on unmodified images and evaluate
all 17 conditions. We compare the stored split with the re-splits by inclusive
percentile rank and report how often the mean FPR exceeds each budget. We use
integer false-positive counts for all comparisons. All seeds have equal test sizes.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

ALPHAS = (0.01, 0.05, 0.10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("sd21_results/outputs_p3"))
    ap.add_argument("--resplits", type=int, default=1000)
    ap.add_argument("--rng_seed", type=int, default=12345)
    ap.add_argument("--split_seed", type=int, default=42)
    args = ap.parse_args()
    if args.resplits < 1:
        ap.error("--resplits must be positive")
    out_txt = args.root / "metrics" / "s1_e2_resplit.txt"
    out_csv = args.root / "metrics" / "s1_e2_resplit.csv"
    lines: list[str] = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    raw = pd.read_csv(args.root / "scores" / "scores_raw.csv", dtype={"prompt_id": str})
    nw = raw[raw.label == 0].copy()
    nw["pid"] = nw.prompt_id.astype(int)
    pids = np.array(sorted(nw.pid.unique()))
    seeds = sorted(nw.seed.unique())
    attacks = sorted(nw.attack_id.unique())
    # score[seed][attack] -> array aligned to pids
    score = {s: {a: g.set_index("pid").score_z.reindex(pids).to_numpy()
                 for a, g in nw[nw.seed == s].groupby("attack_id")} for s in seeds}
    n_cal = len(pids) // 2
    if not n_cal or "none" not in attacks or any(
        a not in score[s] or not np.isfinite(score[s][a]).all() for s in seeds for a in attacks
    ):
        raise ValueError("Expected one finite score per prompt, condition and seed.")
    m = len(pids) - n_cal
    pooled_size = m * len(seeds)
    # ceil((n+1)(1-alpha)) = (n+1) - floor((n+1) * alpha).
    budgets = {al: Fraction(str(al)) for al in ALPHAS}
    ks = {al: n_cal + 1 - int((n_cal + 1) * budgets[al]) for al in ALPHAS}

    def fp_counts(ci, ti):
        """False-positive counts by condition and seed at each budget."""
        res = {al: np.empty((len(attacks), len(seeds)), dtype=np.int64) for al in ALPHAS}
        for j, s in enumerate(seeds):
            cal_sorted = np.sort(score[s]["none"][ci])
            for al in ALPHAS:
                k = ks[al]
                tau = np.inf if k > n_cal else cal_sorted[k - 1]
                for i, a in enumerate(attacks):
                    res[al][i, j] = np.count_nonzero(score[s][a][ti] > tau)
        return res

    # We use the stored split from 05_make_splits.py as the reference.
    cal_split = pd.read_csv(args.root / "splits" / "cal_clean.csv")
    cal_ids = set(cal_split[(cal_split.attack_id == "none") & (cal_split.seed == seeds[0])]
                  .prompt_id.astype(int))
    ci0 = np.array([i for i, p in enumerate(pids) if p in cal_ids])
    ti0 = np.array([i for i, p in enumerate(pids) if p not in cal_ids])
    if len(ci0) != n_cal or any(
        set(cal_split[(cal_split.attack_id == "none") & (cal_split.seed == s)].prompt_id.astype(int))
        != cal_ids for s in seeds
    ):
        raise ValueError("Expected a shared 50/50 calibration partition across seeds.")
    obs = fp_counts(ci0, ti0)

    rng = np.random.default_rng(args.rng_seed)
    R = args.resplits
    sims = {al: np.empty((R, len(attacks), len(seeds)), dtype=np.int64) for al in ALPHAS}
    for r in range(R):
        p = rng.permutation(len(pids))
        res = fp_counts(p[:n_cal], p[n_cal:])
        for al in ALPHAS:
            sims[al][r] = res[al]
        if (r + 1) % 100 == 0:
            print(f"  resplit {r + 1}/{R}", flush=True)

    rows = []
    for al in ALPHAS:
        log(f"\n== alpha={al} (split_seed={args.split_seed} vs {R} re-splits)")
        log(f"{'condition':26s} obs_mean  rs_mean  rs_2.5%  rs_97.5%    pct  P(mean>a)  obs_exc  rs_exc  <=obs  ties  >budget")
        # An integer count x exceeds the budget iff x > floor(size * alpha).
        seed_limit = int(m * budgets[al])
        pooled_limit = int(pooled_size * budgets[al])
        obs_totals = obs[al].sum(axis=1)
        sim_totals = sims[al].sum(axis=2)
        for i, a in enumerate(attacks):
            observed = int(obs_totals[i])
            totals = sim_totals[:, i]
            inclusive = int(np.count_nonzero(totals <= observed))
            ties = int(np.count_nonzero(totals == observed))
            exceed = int(np.count_nonzero(totals > pooled_limit))
            o = observed / pooled_size
            sm = totals / pooled_size
            pct = 100 * inclusive / R
            p_exc = exceed / R
            o_exc = int(np.count_nonzero(obs[al][i] > seed_limit))
            rs_exc = np.count_nonzero(sims[al][:, i, :] > seed_limit) / R
            lo, hi = np.percentile(sm, [2.5, 97.5])
            log(f"{a:26s} {o:.4f}   {sm.mean():.4f}   {lo:.4f}   "
                f"{hi:.4f}   {pct:6.2f}  {p_exc:.3f}      {o_exc}        {rs_exc:.2f}   "
                f"{inclusive:4d}   {ties:3d}   {exceed:4d}")
            rows.append(dict(alpha=al, attack_id=a, obs_seed_mean=o, resplit_mean=sm.mean(),
                             resplit_p2_5=lo, resplit_p97_5=hi,
                             obs_percentile=pct, resplit_p_mean_gt_alpha=p_exc,
                             obs_exceed_seeds=o_exc, resplit_mean_exceed_seeds=rs_exc,
                             resplits=R, resplit_count_le_obs=inclusive, resplit_count_eq_obs=ties,
                             resplit_count_mean_gt_alpha=exceed))
        within_obs = int(np.count_nonzero(obs[al] <= seed_limit))
        within_rs = np.count_nonzero(sims[al] <= seed_limit, axis=(1, 2))
        cond_obs = int(np.count_nonzero(obs_totals > pooled_limit))
        cond_rs = np.count_nonzero(sim_totals > pooled_limit, axis=1)
        log(f"within-budget obs (of {obs[al].size}): {within_obs} | re-split mean={within_rs.mean():.1f} "
            f"(2.5-97.5%: {np.percentile(within_rs, 2.5):.0f}-{np.percentile(within_rs, 97.5):.0f}); "
            f"P(re-split <= obs)={np.mean(within_rs <= within_obs):.3f}")
        log(f"conditions with seed-mean FPR > alpha: obs={cond_obs} | re-split mean={cond_rs.mean():.2f} "
            f"(2.5-97.5%: {np.percentile(cond_rs, 2.5):.0f}-{np.percentile(cond_rs, 97.5):.0f})")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nwritten -> {out_txt}, {out_csv}")


if __name__ == "__main__":
    main()
