"""Regeneration results on held-out source pairs (E8).

Of 200 seed-0 source pairs, 106 belonged to the calibration partition.
We restricted the manuscript analysis to the other 94 pairs and retained
the seed-0 M3 threshold. At strengths 0.2, 0.3 and 0.5, we estimated TPR on
regenerated watermarked images and FPR on regenerated controls, with
Wilson intervals. The all-source results provide a separate diagnostic.
The stored scores support recomputation. The run used one substitute
prompt per pair and one noise draw per image and strength with no
explicit regeneration seed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import conformal_quantile, wilson_ci  # noqa: E402

ALPHAS = (0.05, 0.10, 0.01)
STRENGTHS = (0.2, 0.3, 0.5)


def table(regen: pd.DataFrame, ids: set, tau: float, alpha: float, subset: str) -> list[dict]:
    rows = []
    for s in STRENGTHS:
        sub = regen[np.isclose(regen.strength, s) & regen.pid.isin(ids)]
        wm = sub[sub.source_label == "watermarked"].score_z.to_numpy()
        cl = sub[sub.source_label == "clean"].score_z.to_numpy()
        kw, kc = int(np.sum(wm > tau)), int(np.sum(cl > tau))
        tlo, thi = wilson_ci(kw, len(wm))
        flo, fhi = wilson_ci(kc, len(cl))
        rows.append(dict(subset=subset, method="M3", alpha=alpha, threshold=tau, strength=s,
                         n_wm=len(wm), k_wm=kw, tpr=kw / len(wm), tpr_ci_lo=tlo, tpr_ci_hi=thi,
                         n_clean=len(cl), k_clean=kc, fpr=kc / len(cl), fpr_ci_lo=flo, fpr_ci_hi=fhi,
                         delta_fpr=kc / len(cl) - alpha))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs_p3"))
    ap.add_argument("--fig_out", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    if args.fig_out is None:
        args.fig_out = root / "figures" / "fig6_adaptive_regen_alpha0"
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    regen = pd.read_csv(root / "scores" / "regen_scores.csv", dtype={"image_id": str})
    regen["pid"] = regen.image_id.astype(int)
    cal = pd.read_csv(root / "splits" / "cal_clean.csv")
    test = pd.read_csv(root / "splits" / "test_clean.csv")
    cal0 = cal[(cal.seed == 0) & (cal.attack_id == "none")]
    test0 = test[(test.seed == 0) & (test.attack_id == "none")]
    cal_ids, test_ids = set(cal0.prompt_id.astype(int)), set(test0.prompt_id.astype(int))
    src = set(regen.pid)

    if (cal_ids & test_ids or len(cal0) != 500 or len(test0) != 500
            or cal_ids | test_ids != set(range(1000))):
        raise SystemExit("seed-0 calibration/test halves do not partition 0..999")
    if not regen.image_id.str.fullmatch(r"\d{6}").all():
        raise SystemExit("unexpected image_id format")
    if (src != set(range(200)) or len(src & test_ids) != 94
            or len(regen) != 1200 or set(regen.strength) != set(STRENGTHS)
            or set(regen.source_label) != {"watermarked", "clean"}
            or regen.duplicated(["pid", "strength", "source_label"]).any()
            or not np.isfinite(regen.score_z).all()):
        raise ValueError("E8 requires 200 complete pairs, 94 held out, with one score per image and strength.")
    counts = regen.groupby(["strength", "source_label"]).pid.nunique()
    log("E8 used substitute prompts and one draw per image and strength without an explicit noise seed.")
    log(f"regen rows={len(regen)} sources={len(src)} id range={min(src)}..{max(src)}; "
        f"sources per (strength,label): {sorted(set(counts.tolist()))}")
    log(f"seed-0 none partition: cal={len(cal_ids)} test={len(test_ids)} (disjoint, cover 0..999)")
    log(f"regen sources in calibration half = {len(src & cal_ids)}; in test half = {len(src & test_ids)}")

    thr_file = root / "thresholds" / "thresholds_by_method.csv"
    stored = pd.read_csv(thr_file) if thr_file.exists() else None
    pub = pd.read_csv(root / "metrics" / "e8_adaptive_regen.csv")
    rows = []
    for al in ALPHAS:
        tau = conformal_quantile(cal0.score_z.to_numpy(), al)
        msg = f"alpha={al}: seed-0 M3 threshold recomputed = {tau!r}"
        if stored is not None:
            st = stored[(stored.method == "M3") & np.isclose(stored.alpha, al) & (stored.gen_seed == 0)].threshold
            msg += f"; stored = {float(st.iloc[0])!r}; equal = {bool(np.isclose(st.iloc[0], tau, rtol=0, atol=0))}"
        log(msg)
        full = table(regen, src, tau, al, "all_200")
        p = pub[np.isclose(pub.alpha, al)].sort_values("strength")
        f = pd.DataFrame(full)
        same = np.allclose(p[["tpr", "fpr", "tpr_ci_lo", "fpr_ci_hi"]].to_numpy(),
                           f[["tpr", "fpr", "tpr_ci_lo", "fpr_ci_hi"]].to_numpy(), rtol=0, atol=1e-12)
        log(f"alpha={al}: all-200 re-aggregation reproduces e8_adaptive_regen.csv: {same}")
        if not same:
            raise ValueError("The all-source E8 rates disagree with the stored scores.")
        rows += full + table(regen, src & test_ids, tau, al, "test_half")

    df = pd.DataFrame(rows)
    df.to_csv(root / "metrics" / "e8_adaptive_regen_test_sources.csv", index=False)
    show = df[df.subset == "test_half"][["alpha", "strength", "k_wm", "n_wm", "tpr", "tpr_ci_lo", "tpr_ci_hi",
                                          "k_clean", "n_clean", "fpr", "fpr_ci_lo", "fpr_ci_hi"]]
    log("\ntest-half sources (same seed-0 threshold):")
    log(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    (root / "metrics" / "e8_adaptive_regen_test_sources.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sub = df[(df.subset == "test_half") & np.isclose(df.alpha, 0.05)].sort_values("strength")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(sub.strength, sub.tpr, yerr=[(sub.tpr - sub.tpr_ci_lo).values, (sub.tpr_ci_hi - sub.tpr).values],
                marker="o", capsize=4, label="TPR (regen wm)")
    ax.errorbar(sub.strength, sub.fpr, yerr=[(sub.fpr - sub.fpr_ci_lo).values, (sub.fpr_ci_hi - sub.fpr).values],
                marker="s", capsize=4, label="FPR (regen clean control)")
    ax.axhline(0.05, ls="--", color="black", lw=1, label="alpha=0.05")
    ax.set_xlabel("Regeneration strength")
    ax.set_ylabel("rate")
    ax.set_title(f"E8 diffusion-regeneration (M3), test-half sources (n={int(sub.n_wm.iloc[0])})")
    ax.legend()
    fig.tight_layout()
    args.fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig_out.with_suffix(".pdf"))
    fig.savefig(args.fig_out.with_suffix(".png"), dpi=150)
    print(f"written -> {root / 'metrics' / 'e8_adaptive_regen_test_sources.csv'}, {args.fig_out}.pdf")


if __name__ == "__main__":
    main()
