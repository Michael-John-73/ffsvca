"""We verify the distributed files and compare the regenerated tables with our study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_files() -> None:
    """We check the complete list before starting either analysis."""
    seen = set()
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(path.is_relative_to(ROOT) and path.is_file(), "Missing file or invalid path: " + name)
        check(path not in seen, "Duplicate entry: " + name)
        check(digest(path) == expected, "Checksum mismatch: " + name)
        seen.add(path)
    check(ROOT / "revised/reproduce.py" in seen, "Missing analysis entry")
    check(ROOT / "generation/fresh_run.py" in seen, "Missing generation entry")
    print(f"PASS | distribution | {len(seen)} files", flush=True)


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, "-s", "-B", "-X", "utf8", str(ROOT / script), *args],
                   cwd=ROOT, check=True)


def read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def validate_results(output: Path, full: bool, strict: bool) -> None:
    """We compare the displayed cells and both auxiliary CSVs with the archived tables."""
    report = json.loads((output / "verification.json").read_bytes())
    check(report["status"] == "PASS" and report["strict"] == strict, "Analysis incomplete")
    check(report["mode"] == ("full" if full else "quick"), "Unexpected analysis mode")
    expected = {f"table{i:02d}.csv" for i in range(1, 11)}
    expected.update(("table03_counts_and_changes.csv", "table04_sensitivity.csv"))
    check(expected == {p.name for p in (output / "tables").glob("*.csv")}, "Table inventory")
    for name in sorted(expected):
        source = ROOT / "docs/tables" / name
        actual = output / "tables" / name
        if strict:
            check(digest(actual) == digest(source), "Table byte mismatch: " + name)
        else:
            # We permit numerical rounding only for the unrounded auxiliary fields.
            ref = read_csv(source)
            data = read_csv(actual)
            if ref != data and name == "table04_sensitivity.csv":
                import math
                check(ref[0] == data[0], "Sensitivity columns")
                for row, (a, b) in enumerate(zip(ref[1:], data[1:], strict=True), 2):
                    for col, (x, y) in enumerate(zip(a, b, strict=True)):
                        if x != y:
                            check(ref[0][col].startswith("p_") and
                                  math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-14),
                                  f"{name} row {row}, {ref[0][col]}")
            else:
                check(ref == data, "Table mismatch: " + name)
    if full:
        check(len(report["replay"]["files"]) == 46, "Incomplete CSV replay")
        check(set(report["replay"]["figure_byte_match"]) ==
              {"primary_map.pdf", "ext_regen.pdf"}, "Figure inventory")
    print("PASS | Tables 1-10 and both supporting CSVs |", output / "verification.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--files-only", action="store_true", help="Distribution and input checks only")
    mode.add_argument("--full", action="store_true", help="Full CPU analysis and Figures 2 and 3")
    mode.add_argument("--strict", action="store_true", help="Full CPU analysis with byte comparison")
    parser.add_argument("--out", type=Path, help="New directory for numerical results")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("Python 3.11 or later required. We tested Python 3.12.10.")
    if args.files_only and args.out:
        parser.error("--files-only has no numerical output")
    validate_files()
    run("generation/fresh_run.py")
    if args.files_only:
        return
    full = args.full or args.strict
    label = "strict" if args.strict else "full" if full else "quick"
    dest = (args.out or ROOT / "results" /
            (label + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))).resolve()
    check(not dest.exists(), "Output directory already exists: " + str(dest))
    for protected in ("revised", "generation", "docs", ".git"):
        check(not dest.is_relative_to(ROOT / protected), "Output path overlaps " + protected)
    options = ["--mode", "full"] if full else []
    if args.strict:
        options.append("--strict")
    run("revised/reproduce.py", *options, "--out", str(dest))
    validate_results(dest, full, args.strict)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"FAILED | {exc}")
