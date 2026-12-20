"""Consistency checks on the archived evaluation outputs.

We checked the score table, condition identifiers, threshold methods,
metric files, calibration sizes, output text and empirical FPR range.
For E7, E8 and E9, missing files produce informational messages. If present,
these files enter the size checks. The E9 output directory retains its earlier
name. The manuscript describes DWT-DCT-SVD in Appendix C.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

EXPECTED_ATTACKS = {
    "none",
    "jpeg_q50", "jpeg_q30", "jpeg_q70", "jpeg_q90",
    "rotation", "cropping", "blurring",
    "noise_s003", "noise_s001", "noise_s005", "noise_s008",
    "jpeg+cropping", "cropping+jpeg", "blurring+noise",
    "rotation+cropping+jpeg", "noise+blurring+jpeg",
}
FORBIDDEN_STRINGS = ["optimized_wm5-30_embedding-step-500", "w_up_radius=30"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs_p3"))
    args = ap.parse_args()

    log = []
    fails = 0
    def check(name: str, ok: bool, msg: str = ""):
        nonlocal fails
        status = "PASS" if ok else "FAIL"
        line = f"[{status}] {name}: {msg}"
        log.append(line); print(line)
        if not ok: fails += 1

    # Q1
    raw = args.root / "scores" / "scores_raw.csv"
    if raw.exists():
        df = pd.read_csv(raw)
        check("Q1 scores_raw", df["score_z"].notna().all()
              and set(df.label.unique()).issubset({0, 1}),
              f"{len(df)} rows, labels={set(df.label.unique())}")
        # Q2
        check("Q2 attack_set", set(df.attack_id.unique()) == EXPECTED_ATTACKS,
              f"got {sorted(set(df.attack_id.unique()))}")
    else:
        check("Q1 scores_raw", False, f"missing {raw}")
        check("Q2 attack_set", False, "skipped")

    # Q3
    thp = args.root / "thresholds" / "thresholds_by_method.csv"
    if thp.exists():
        th = pd.read_csv(thp)
        methods_ok = set(th.method.unique()) == {"M1", "M2", "M3"}
        check("Q3 thresholds", methods_ok, f"methods={sorted(th.method.unique())}")
    else:
        check("Q3 thresholds", False, f"missing {thp}")

    # Q4. Core metric files
    metrics = args.root / "metrics"
    for name in ["e1_threshold_comparison.csv", "e1_mcnemar.csv",
                 "e2_fpr_drift.csv",
                 "e4_calibration_size.csv", "e5_failure_conditions.csv"]:
        p = metrics / name
        ok = p.exists() and p.stat().st_size > 0
        check(f"Q4 {name}", ok, f"size={p.stat().st_size if p.exists() else 'NA'}")

    # Q4b. MS COCO and regeneration metrics, if available
    for name in ["e7_coco_real_fpr.csv", "e8_adaptive_regen.csv"]:
        p = metrics / name
        if p.exists():
            ok = p.stat().st_size > 0
            check(f"Q4b {name}", ok, f"size={p.stat().st_size}")
        else:
            log.append(f"[INFO] Q4b {name} not present (optional, needs external scoring)")

    # Q4c. DWT-DCT-SVD metrics, if available (Appendix C)
    # The output directory retains its original name.
    appd_metrics = metrics.parent.parent / "outputs_p3_appd" / "metrics"
    p = appd_metrics / "e9_dwtdctsvd_comparator.csv"
    if p.exists():
        ok = p.stat().st_size > 0
        check("Q4c e9_dwtdctsvd_comparator.csv", ok, f"size={p.stat().st_size}")
    else:
        log.append(
            "[INFO] Q4c e9_dwtdctsvd_comparator.csv not present "
            "(optional, Appendix C DWT-DCT-SVD cross-family comparator)"
        )

    # Q5
    e4p = metrics / "e4_calibration_size.csv"
    if e4p.exists():
        e4 = pd.read_csv(e4p)
        ok = set(e4.size_requested.unique()).issubset({30, 50, 100, 200, 500})
        check("Q5 E4 sizes", ok, f"sizes={sorted(e4.size_requested.unique())}")

    # Q6
    scan_dirs = [args.root / "manifests", args.root / "logs"]
    found = []
    for d in scan_dirs:
        if not d.exists(): continue
        for f in d.rglob("*"):
            if f.is_file() and f.suffix in {".json", ".log", ".txt", ".csv"}:
                try:
                    text = f.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for s in FORBIDDEN_STRINGS:
                    if s in text:
                        found.append(f"{f}:{s}")
    check("Q6 no forbidden strings", not found, f"matches={found}")

    # Q7
    e1p = metrics / "e1_threshold_comparison.csv"
    if e1p.exists():
        e1 = pd.read_csv(e1p)
        ok = (e1.empirical_fpr <= 1.0).all() and (e1.empirical_fpr >= 0.0).all()
        check("Q7 e1_fpr_range", ok, f"min={e1.empirical_fpr.min()}, max={e1.empirical_fpr.max()}")

    out = args.root / "logs" / "quality_checks.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"[17] {fails} failures -> {out}")
    sys.exit(1 if fails > 0 else 0)


if __name__ == "__main__":
    main()
