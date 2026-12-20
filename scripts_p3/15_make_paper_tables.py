"""
scripts_p3/15_make_paper_tables.py

We export supporting CSVs from the stored evaluation metrics. Their legacy
table numbers can differ from those in the current manuscript. E8 uses only
the held-out test_half rows from 28_e8_test_sources.py. We retain the historical
all-source metrics separately. The legacy safe/unsafe fields describe empirical
budget comparisons, without a guarantee of compliance.

Tables produced (default alpha = 0.05):
    Table 1: threshold method comparison (M1/M2/M3) at alpha=0.05
    Table 2: FPR drift summary per family + worst-case (M3 only)
    Table 3: failure-condition summary (V_t, ViolationRate, OOD drift)
    Table 4: calibration-size sensitivity (E4)
    Table 5: COCO real FPR (E7)
    Table 6: regeneration TPR/FPR vs strength (E8)
    operating_range_summary.csv (condition-seed counts and separate condition means)
    final_summary.csv (one row per gen_seed, method, alpha and condition)
        The gen_seed=all rows summarize the seeds. Their E2 fpr_violation
        counts individual seeds above budget, not violations of the mean.

Output dirs:
    outputs_p3/tables/ (paper tables)
    outputs_p3/metrics/ (summary CSVs)
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

import pandas as pd


def write_operating_range_summary(e2: pd.DataFrame, out: Path) -> None:
    df = e2[(e2.attack_id != "_worst") & (e2.gen_seed != "all")]
    rows = []
    for (alpha, method), sub in df.groupby(["alpha", "method"]):
        rates = sub.pivot(index="attack_id", columns="gen_seed", values="empirical_fpr")
        if rates.isna().any().any():
            raise ValueError(f"Incomplete E2 condition/seed grid for {method}, alpha={alpha}")
        # We compare sums of the stored decimal rates to include ties exactly.
        limit = Decimal(str(alpha)) * len(rates.columns)
        within = sum(sum(Decimal(str(x)) for x in row) <= limit
                     for row in rates.itertuples(index=False, name=None))
        safe = sub[sub.empirical_fpr <= alpha]
        unsafe = sub[sub.empirical_fpr > alpha]
        safe_fams = set(safe.family.unique()) - set(unsafe.family.unique())
        unsafe_fams = set(unsafe.family.unique())
        rows.append({
            "alpha": alpha, "method": method,
            "n_attacks": int(len(sub)),
            "n_safe": int(len(safe)),
            "n_unsafe": int(len(unsafe)),
            "n_conditions": len(rates),
            "n_conditions_within_budget": within,
            "n_conditions_above_budget": len(rates) - within,
            "safe_families": ";".join(sorted(safe_fams)),
            "unsafe_families": ";".join(sorted(unsafe_fams)),
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def write_final_summary(metrics_dir: Path, out: Path) -> None:
    e1 = pd.read_csv(metrics_dir / "e1_threshold_comparison.csv")
    e2 = pd.read_csv(metrics_dir / "e2_fpr_drift.csv")
    e2 = e2[e2.attack_id != "_worst"]
    e5 = pd.read_csv(metrics_dir / "e5_failure_conditions.csv")
    ci_p = metrics_dir / "ci_bootstrap.csv"
    ci = pd.read_csv(ci_p) if ci_p.exists() else pd.DataFrame()

    seed_key = ["gen_seed", "method", "alpha"]
    key = seed_key + ["attack_id"]
    if e2.duplicated(key).any():
        raise ValueError("E2 has duplicate condition rows within a seed, method and budget.")
    e2_keep = e2[key + ["family", "empirical_fpr", "empirical_tpr",
                        "calibration_error", "delta_fpr", "fpr_violation"]]
    merged = e2_keep.copy()
    if not ci.empty:
        merged = merged.merge(ci, on=key, how="left", validate="one_to_one", suffixes=("", "_ci"))
    e5 = e5.rename(columns={"ViolationRate": "violation_rate"})
    merged = merged.merge(e5[seed_key + ["violation_rate"]], on=seed_key, how="left",
                          validate="many_to_one")
    e1_keep = e1.loc[e1.attack_id == "none", seed_key + [
        "empirical_fpr", "empirical_tpr", "calibration_error"]].rename(columns={
        "empirical_fpr": "e1_fpr_none",
        "empirical_tpr": "e1_tpr_none",
        "calibration_error": "e1_ce_none",
    })
    merged = merged.merge(e1_keep, on=seed_key, how="left", validate="many_to_one")
    if merged[["violation_rate", "e1_fpr_none", "e1_tpr_none", "e1_ce_none"]].isna().any().any():
        raise ValueError("Missing E1 control or E5 violation rate for an E2 seed, method and budget.")

    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_dir", type=Path, default=Path("outputs_p3/metrics"))
    ap.add_argument("--out_dir", type=Path, default=Path("outputs_p3/tables"))
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- Table 1 ---
    e1 = pd.read_csv(args.metrics_dir / "e1_threshold_comparison.csv")
    t1 = e1[(e1.alpha == args.alpha) & (e1.gen_seed != "all")].pivot_table(
        index="attack_id", columns="method",
        values=["empirical_fpr", "empirical_tpr", "calibration_error"],
    ).round(4)
    t1.to_csv(args.out_dir / f"table1_threshold_comparison_alpha{args.alpha}.csv")

    # --- Table 2 ---
    e2 = pd.read_csv(args.metrics_dir / "e2_fpr_drift.csv")
    t2 = e2[(e2.alpha == args.alpha) & (e2.method == "M3")]
    t2.to_csv(args.out_dir / f"table2_fpr_drift_m3_alpha{args.alpha}.csv", index=False)

    # --- Table 3 ---
    e5 = pd.read_csv(args.metrics_dir / "e5_failure_conditions.csv")
    t3 = e5[e5.alpha == args.alpha]
    t3.to_csv(args.out_dir / f"table3_failure_conditions_alpha{args.alpha}.csv",
              index=False)

    # --- Table 4 ---
    e4_path = args.metrics_dir / "e4_calibration_size.csv"
    if e4_path.exists():
        e4 = pd.read_csv(e4_path)
        t4 = e4[e4.alpha == args.alpha]
        t4.to_csv(args.out_dir / f"table4_calibration_size_alpha{args.alpha}.csv",
                  index=False)

    # --- Table 5: COCO real FPR (E7) ---
    e7_path = args.metrics_dir / "e7_coco_real_fpr.csv"
    if e7_path.exists():
        e7 = pd.read_csv(e7_path)
        t5 = e7[e7.alpha == args.alpha]
        t5.to_csv(args.out_dir / f"table5_coco_real_fpr_alpha{args.alpha}.csv",
                  index=False)

    # --- Table 6: E8 held-out sources only ---
    e8_path = args.metrics_dir / "e8_adaptive_regen_test_sources.csv"
    if e8_path.exists():
        e8 = pd.read_csv(e8_path)
        t6 = e8[(e8.alpha == args.alpha) & (e8.subset == "test_half")]
        if t6.empty:
            raise ValueError(f"No held-out E8 estimates for alpha={args.alpha}")
        t6.to_csv(args.out_dir / f"table6_adaptive_regen_alpha{args.alpha}.csv",
                  index=False)
    elif (args.metrics_dir / "e8_adaptive_regen.csv").exists():
        print("[15] We skipped E8 because only historical all-source estimates are available.")

    # --- Table 7: DwtDctSvd cross-family comparator (E9, Appendix C) ---
    # Appendix C uses a separate output root (outputs_p3_appd/).
    appd_root = args.metrics_dir.parent.parent / "outputs_p3_appd"
    e9_path = appd_root / "metrics" / "e9_dwtdctsvd_comparator.csv"
    if e9_path.exists():
        e9 = pd.read_csv(e9_path)
        t7 = e9[e9.alpha == args.alpha]
        t7_out_dir = appd_root / "tables"
        t7_out_dir.mkdir(parents=True, exist_ok=True)
        t7.to_csv(t7_out_dir / f"table7_dwtdctsvd_comparator_alpha{args.alpha}.csv",
                  index=False)

    # --- Absorbed: operating-range + final summary ---
    write_operating_range_summary(
        e2, args.metrics_dir / "operating_range_summary.csv")
    write_final_summary(args.metrics_dir,
                        args.metrics_dir / "final_summary.csv")

    print(f"[15] paper tables + summaries -> {args.out_dir} + {args.metrics_dir}")


if __name__ == "__main__":
    main()
