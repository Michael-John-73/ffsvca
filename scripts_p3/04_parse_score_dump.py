"""Conversion of ROBIN distance files to a common score table.

We combined the scores.json files under the input directory and looked up
each condition in the manifest. We defined score_z as the negative distance,
so higher values favor watermark detection. Labels 0 and 1 denote
non-watermarked and watermarked images, respectively.

The default output is outputs_p3/scores/scores_raw.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_family_map(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {a["id"]: a["family"] for a in manifest["attacks"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_dir", type=Path, required=True,
                    help="Directory holding <attack_id>/scores.json subfolders")
    ap.add_argument("--manifest", type=Path,
                    default=Path("outputs_p3/manifests/attack_manifest.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("outputs_p3/scores/scores_raw.csv"))
    args = ap.parse_args()

    family_map = load_family_map(args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    n_files = 0
    for jf in sorted(args.scores_dir.rglob("scores.json")):
        n_files += 1
        data = json.loads(jf.read_text(encoding="utf-8"))
        attack_id = data.get("attack_id") or jf.parent.name
        fam = family_map.get(attack_id, "unknown")
        for item in data.get("items", []):
            d = float(item["distance"])
            rows.append({
                "prompt_id": str(item["prompt_id"]),
                "seed":      int(item.get("seed", 0)),
                "attack_id": attack_id,
                "family":    fam,
                "label":     int(item["label"]),
                "distance":  d,
                "score_z":   -d,
            })

    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_id", "seed", "attack_id",
                                          "family", "label", "distance", "score_z"])
        w.writeheader()
        w.writerows(rows)
    print(f"[04] {n_files} json files, {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
