# CPU reproduction from stored scores

[Study and figures](../README.md) · [Ten tables](../docs/TABLES.md) · [Data dictionary](../docs/DATA.md) · [Optional image generation](../generation/README.md)

We run [verify.py](../verify.py) from the repository root for the complete package. On this page we run the underlying [reproduce.py](reproduce.py) directly for the CPU analysis. We use the archived detector scores for all numerical checks in this directory. We keep the original scores, prompt splits and validation records unchanged. We edited the explanatory text in the external and WAM summaries and in the WAM score metadata. We preserve the three earlier file digests under `original_metadata_sha256` in [source_hashes.json](supplement/source_hashes.json) and verify the distributed files against their current digests. We write each run to a new directory under `revised/results/`.

## Environment

We used 64-bit Python 3.12.10 on Windows. We run the quick check with Python 3.11 or later using only the standard library. For the full analysis we use [five direct dependencies](requirements.txt). We record the [study environment](cpu-recorded.txt) and the [separate clean installation](../docs/cpu-tested.txt) for version comparisons.

We run the following commands from the **repository root** after extracting the complete ZIP or cloning the repository. We use `python` for a Python 3.12 interpreter on Windows. We run without administrator privileges.

### Windows PowerShell

```powershell
python --version
python -s -B -X utf8 revised/reproduce.py
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -s -B -X utf8 revised/reproduce.py --mode full
```

### POSIX shell

We provide the equivalent commands for a POSIX shell. We tested the Windows configuration.

```sh
python3.12 -s -B -X utf8 revised/reproduce.py
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -s -B -X utf8 revised/reproduce.py --mode full
```

## What we verify

| Mode | Additional arguments | Checks |
|---|---|---|
| Quick | None | Input checksums, split and seed identities, score grids, Figure 1 decisions, matched counts, direct bootstrap tails, paired photograph tests and 12 table files |
| Full | `--mode full` | Quick checks, 46 recalculated CSVs, 20,000 bootstrap draws, prompt re-splits and redrawn Figures 2 and 3 |
| Strict | `--mode full --strict` | Full checks with byte equality for all 46 CSVs and both figure PDFs |

We use the recorded Monte Carlo counts and re-split frequencies in quick mode. In full mode, we recalculate 44 reference CSVs and two independent seed-0 summaries. We use four OpenBLAS threads and the Agg backend, disable CUDA for score analysis and retain the original calculation order. We do not run a diffusion model in any CPU mode.

We apply the strict comparison on Windows with the following command.

```powershell
.\.venv\Scripts\python.exe -s -B -X utf8 revised/reproduce.py --mode full --strict
```

We compare general CSV fields in full mode with a relative tolerance of 1e-12 or an absolute tolerance of 1e-14 for floating-point values. We still check labels, counts and row order. We independently require exact hashes for `external/e9.csv`, `external/e10.csv`, `external/e10_means.csv` and `learned/wam.csv` in the matched analysis. We record PDF hash matches in both full modes. We use strict mode to detect differences from the recorded bytes, including changes in font rendering or numerical libraries.

## Outputs and verification

We print the output directory when we start [the analysis](reproduce.py). We use `--out` with a new path outside the input directories to choose a different destination. We never reuse an existing output folder.

| Relative path inside a completed run | Contents |
|---|---|
| `verification.json` | Mode, status, versions, counts, supported conditions, sensitivity check and, for full mode, file comparisons |
| `tables/table01.csv` … `tables/table10.csv` | Numerical counterparts of [Tables 1–10](../docs/TABLES.md) |
| `tables/table03_counts_and_changes.csv` | Counts and changes from the unmodified controls for M1–M3 |
| `tables/table04_sensitivity.csv` | Bootstrap comparisons for 51 budget–condition combinations |
| `operating_map_5pct.csv`, `bootstrap_direct.csv`, `details.json` | Five-seed M3 results, direct tails and fixed-sample checks |
| `recomputed/` | Full-mode CSV outputs grouped by analysis |
| `figures/primary_map.pdf`, `figures/ext_regen.pdf` | Full-mode reconstructions of Figures 2 and 3 |

We expect `status` to equal `PASS`, `above_seed` to equal 35, `above_mean` to equal 7, and `table_count` to equal 10. We identify the same four entries in `supported` at the 5% budget in all modes.

```text
noise_s003
noise_s005
noise_s008
blurring+noise
```

We report the 1% sensitivity case separately in [Table 4](../docs/TABLES.md#table-4). We interpret a nonzero process exit or an absent final report as an incomplete run. We check the [repository digests](../SHA256SUMS) first if any file differs, then compare the actual interpreter and packages with the version records. We use the [optional generation workflow](../generation/README.md) only for new images and model inference.
