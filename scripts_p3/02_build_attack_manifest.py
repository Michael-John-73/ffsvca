"""Post-processing manifest for the 17 evaluation conditions.

We included one unmodified control (none), 11 single-stage conditions,
three two-stage composites and two three-stage composites. Each JPEG quality
and noise level has a separate identifier. We applied composite operations
in the order listed in stages, from left to right in the identifier.

The scoring routines in _attack_scoring_common.py read
outputs_p3/manifests/attack_manifest.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ATTACK_MANIFEST = {
    "alpha_policy": {"primary": 0.05, "secondary": [0.10, 0.01]},
    "severity": {
        "jpeg": {"primary_quality": 50, "sweep_quality": [30, 50, 70, 90]},
        "rotation": {"degrees": 10},
        "cropping": {"ratio": 0.80},
        "blurring": {"kernel": 5, "sigma": 1.0},
        "noise": {"primary_sigma": 0.03, "sweep_sigma": [0.01, 0.03, 0.05, 0.08]},
    },
    "attacks": [
        # Unmodified control
        {"id": "none", "family": "ID-single", "stages": []},
        # JPEG quality levels (reference quality 50)
        {"id": "jpeg_q50", "family": "ID-single", "stages": [{"op": "jpeg", "quality": 50}]},
        {"id": "jpeg_q30", "family": "ID-single", "stages": [{"op": "jpeg", "quality": 30}]},
        {"id": "jpeg_q70", "family": "ID-single", "stages": [{"op": "jpeg", "quality": 70}]},
        {"id": "jpeg_q90", "family": "ID-single", "stages": [{"op": "jpeg", "quality": 90}]},
        # Single operations at fixed severity
        {"id": "rotation", "family": "ID-single", "stages": [{"op": "rotation", "degrees": 10}]},
        {"id": "cropping", "family": "ID-single", "stages": [{"op": "cropping", "ratio": 0.80}]},
        {"id": "blurring", "family": "ID-single", "stages": [{"op": "blurring", "kernel": 5, "sigma": 1.0}]},
        # Additive noise levels (reference sigma 0.03)
        {"id": "noise_s003", "family": "ID-single", "stages": [{"op": "noise", "sigma": 0.03}]},
        {"id": "noise_s001", "family": "ID-single", "stages": [{"op": "noise", "sigma": 0.01}]},
        {"id": "noise_s005", "family": "ID-single", "stages": [{"op": "noise", "sigma": 0.05}]},
        {"id": "noise_s008", "family": "ID-single", "stages": [{"op": "noise", "sigma": 0.08}]},
        # Two-stage composites in application order
        {"id": "jpeg+cropping", "family": "same-family composite", "stages": [
            {"op": "jpeg", "quality": 50}, {"op": "cropping", "ratio": 0.80}]},
        {"id": "cropping+jpeg", "family": "same-family composite", "stages": [
            {"op": "cropping", "ratio": 0.80}, {"op": "jpeg", "quality": 50}]},
        {"id": "blurring+noise", "family": "same-family composite", "stages": [
            {"op": "blurring", "kernel": 5, "sigma": 1.0}, {"op": "noise", "sigma": 0.03}]},
        # Three-stage composites in application order
        {"id": "rotation+cropping+jpeg", "family": "cross-family composite", "stages": [
            {"op": "rotation", "degrees": 10}, {"op": "cropping", "ratio": 0.80}, {"op": "jpeg", "quality": 50}]},
        {"id": "noise+blurring+jpeg", "family": "cross-family composite", "stages": [
            {"op": "noise", "sigma": 0.03}, {"op": "blurring", "kernel": 5, "sigma": 1.0}, {"op": "jpeg", "quality": 50}]},
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs_p3/manifests/attack_manifest.json"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ATTACK_MANIFEST, indent=2), encoding="utf-8")
    n_total = len(ATTACK_MANIFEST["attacks"])
    assert n_total == 17, f"expected 17 attack_ids in the manifest, got {n_total}"
    print(f"[02] Wrote {n_total} attacks -> {args.out}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
