"""We evaluate the archived SD 2.1-base scores at fixed per-seed thresholds.

The primary pooled test clusters the five decisions for each test prompt. We
also report a prompt bootstrap and an exploratory two-way analysis by prompt
and initial latent RNG ID. Holm adjustment covers all 17 conditions separately
for each test and budget. These diagnostics hold calibration fixed and cannot
account for dependence between calibration and test scores across seeds.

Public release: python scripts_p3/26_pooled_cluster_test.py --root outputs_p3
Local archive:  python scripts_p3/26_pooled_cluster_test.py --root sd21_results/outputs_p3
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

ALPHAS = (0.01, 0.05, 0.10)
B = 20000


def tau(cal: np.ndarray, a: float) -> float:
    k = ceil((len(cal) + 1) * (1 - Fraction(str(a))))
    return np.inf if k > len(cal) else float(np.sort(cal)[k - 1])


def holm(p: np.ndarray, level: float = 0.05) -> np.ndarray:
    rej = np.zeros(len(p), bool)
    for rank, i in enumerate(np.argsort(p)):
        if p[i] <= level / (len(p) - rank):
            rej[i] = True
        else:
            break
    return rej


def holm_adjust(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    rej = np.zeros(len(p), bool)
    if ok.any():
        rej[order[: np.max(np.nonzero(ok)[0]) + 1]] = True
    return rej


def bootstrap_p(hits: np.ndarray, total: int, alpha: float, rng: np.random.Generator) -> float:
    """One-sided prompt bootstrap under the null boundary, including ties."""
    # X* / N - X / N + alpha >= X / N. The left count X* is integral.
    cutoff = ceil(2 * int(hits.sum()) - Fraction(str(alpha)) * total)
    exceedances = 0
    for start in range(0, B, 1000):
        idx = rng.integers(0, len(hits), size=(min(B-start, 1000), len(hits)))
        exceedances += int(np.count_nonzero(hits[idx].sum(axis=1) >= cutoff))
    return exceedances / B


def two_way_se(ind: np.ndarray, latent_ids: np.ndarray) -> float:
    """Exploratory SE for the pooled mean, with G/(G-1) per variance component."""
    residual = ind - ind.mean()

    def variance(sums: np.ndarray) -> float:
        g = sums.size
        return float(g / (g - 1) * np.sum(sums ** 2) / ind.size ** 2)

    # Each (prompt k, latent RNG ID k+s) intersection contains one decision.
    _, groups = np.unique(latent_ids.ravel(), return_inverse=True)
    by_id = np.bincount(groups, weights=residual.ravel())
    v = variance(residual.sum(axis=0)) + variance(by_id) - variance(residual)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("Nonpositive or undefined two-way variance for the pooled test")
    return float(np.sqrt(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("outputs_p3"),
                    help="Directory containing scores/ and splits/. Results go to metrics/.")
    ROOT = ap.parse_args().root
    (ROOT / "metrics").mkdir(exist_ok=True)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    raw = pd.read_csv(ROOT / "scores" / "scores_raw.csv", dtype={"prompt_id": str})
    raw["pid"] = raw.prompt_id.astype(int)
    cal_split = pd.read_csv(ROOT / "splits" / "cal_clean.csv")
    seeds = [int(s) for s in sorted(raw.seed.unique())]
    cal_sets = {s: set(cal_split[(cal_split.attack_id == "none") & (cal_split.seed == s)].prompt_id.astype(int))
                for s in seeds}
    if any(cal_sets[s] != cal_sets[seeds[0]] for s in seeds):
        raise SystemExit("calibration prompts differ across seeds")
    cal_ids = cal_sets[seeds[0]]
    raw["is_cal"] = raw.pid.isin(cal_ids)
    attacks = sorted(raw.attack_id.unique())
    nw = raw[raw.label == 0]
    test_pids = np.array(sorted(set(nw.pid) - cal_ids))
    log(f"seeds={seeds} conditions={len(attacks)} cal prompts={len(cal_ids)} test prompts={len(test_pids)} "
        f"(same partition in every seed: True)")

    if (seeds != list(range(5)) or len(attacks) != 17 or len(cal_ids) != 500
            or len(test_pids) != 500 or len(nw) != 85000
            or nw.duplicated(["pid", "seed", "attack_id"]).any()
            or not np.isfinite(nw.score_z).all()):
        raise ValueError("Expected complete scores for 1,000 prompts, 17 conditions and five seeds.")
    # gen_pairs_cuda.py sets the initial latent RNG seed to k+s.
    offsets = np.asarray(seeds)[:, None]
    cal_latents = offsets + np.array(sorted(cal_ids))
    test_latents = offsets + test_pids
    shared = np.intersect1d(cal_latents, test_latents)
    overlap = int(np.isin(test_latents, shared).sum())
    log(f"Initial latent RNG IDs (k+s): total distinct={np.union1d(cal_latents, test_latents).size}, "
        f"calibration={np.unique(cal_latents).size}, test={np.unique(test_latents).size}, "
        f"shared={shared.size}, test pairs sharing an ID with another seed's calibration data="
        f"{overlap}/{test_latents.size}")
    log("Within each seed the two ID sets are disjoint. Reused IDs do not imply duplicate images.")
    log("Exploratory two-way z tests cluster test decisions by prompt and initial latent RNG ID. "
        "Thresholds remain fixed. Cross-seed calibration/test dependence may remain.")

    def scores(s, a, cal):
        d = nw[(nw.seed == s) & (nw.attack_id == a) & (nw.is_cal == cal)].sort_values("pid")
        return d.pid.to_numpy(), d.score_z.to_numpy()

    log("The independent binomial calculation is a reference only. Inference uses prompt clusters.")
    log("We count bootstrap ties by comparing integer false-positive counts at the null boundary.")
    rng = np.random.default_rng(0)
    for al in ALPHAS:
        th = {s: tau(scores(s, "none", True)[1], al) for s in seeds}
        obs_p, n_exc, pooled_p, rows = [], 0, [], []
        for a in attacks:
            ind = []
            for s in seeds:
                pid, sc = scores(s, a, False)
                if not np.array_equal(pid, test_pids):
                    raise SystemExit("test prompts not aligned")
                ind.append(sc > th[s])
            ind = np.array(ind, dtype=bool)  # seeds x prompts
            m = ind.shape[1]
            for x in ind.sum(1):
                obs_p.append(binom.sf(x - 1, m, al))
                n_exc += int(int(x) > m * Fraction(str(al)))
            hits = ind.sum(axis=0)
            X = int(hits.sum())
            pooled_p.append(binom.sf(X - 1, ind.size, al))
            phat = X / ind.size
            se = (hits / len(seeds)).std(ddof=1) / np.sqrt(m)
            se_two = two_way_se(ind, test_latents)
            z = (phat - al) / se if se > 0 else np.inf * np.sign(phat - al)
            p_boot = bootstrap_p(hits, ind.size, al, rng)
            deff = float(np.var(hits, ddof=1) / (len(seeds) * phat * (1 - phat))) if 0 < phat < 1 else np.nan
            rho = np.nan
            if ind.std(1).min() > 0:
                rho = float(np.mean(np.corrcoef(ind)[np.triu_indices(len(seeds), 1)]))
            rows.append(dict(alpha=al, condition=a, X=X, fpr_pooled=phat,
                             p_indep=pooled_p[-1], p_cluster_z=float(norm.sf(z)), p_cluster_boot=p_boot,
                             deff=deff, rho_fp=rho, se_two_way=se_two,
                             p_two_way_z=float(norm.sf((phat - al) / se_two))))
        obs_p = np.array(obs_p)
        log(f"\nalpha={al}: exceedances {n_exc}/85; unadjusted p<=.05: {int((obs_p <= .05).sum())}; "
            f"Holm: {int(holm(obs_p).sum())}; BH: {int(bh(obs_p).sum())}; "
            f"85-observation family: min raw p={obs_p.min():.4g}, min Holm-adjusted p={holm_adjust(obs_p).min():.4g}")
        df = pd.DataFrame(rows)
        df["holm_indep"] = holm(df.p_indep.to_numpy())
        df["holm_cluster_z"] = holm(df.p_cluster_z.to_numpy())
        df["holm_cluster_boot"] = holm(df.p_cluster_boot.to_numpy())
        df["holm_two_way_z"] = holm(df.p_two_way_z.to_numpy())
        for c in ("p_indep", "p_cluster_z", "p_cluster_boot", "p_two_way_z"):
            df[f"{c}_holm_adj"] = holm_adjust(df[c].to_numpy())
        show = df[(df.fpr_pooled > al) | df.holm_indep]
        log(show[["condition", "X", "fpr_pooled", "p_indep", "holm_indep", "p_cluster_z", "p_cluster_z_holm_adj",
                  "holm_cluster_z", "p_cluster_boot", "p_cluster_boot_holm_adj", "holm_cluster_boot", "deff",
                  "rho_fp", "se_two_way", "p_two_way_z", "p_two_way_z_holm_adj", "holm_two_way_z"]]
            .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        df.to_csv(ROOT / "metrics" / f"pooled_cluster_test_alpha{al}.csv", index=False)

    coco = pd.read_csv(ROOT / "scores" / "coco_real_scores.csv")
    log("\n== E7 COCO (seed-0 thresholds)")
    for al in ALPHAS:
        t0 = tau(scores(0, "none", True)[1], al)
        for a in ("none", "jpeg_q50"):
            v = coco[coco.attack_id == a].score_z.to_numpy()
            log(f"alpha={al} {a:9s}: FPR={np.mean(v > t0):.4f} ({int(np.sum(v > t0))}/{len(v)})")

    out = ROOT / "metrics" / "pooled_cluster_test.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
