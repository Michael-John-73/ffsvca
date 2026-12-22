# CPU reanalysis of fixed-threshold watermark detection

We measured how post-processing changes a detector’s false-positive rate (FPR) and true-positive rate (TPR) when its threshold stays fixed. This directory contains the stored scores, numerical results and Python code for the revised study. The analysis uses only files in this directory. It runs offline after dependency installation.

## What we measured

We used 500 calibration prompts and 500 held-out prompts in each of five ROBIN generation runs. At a 5% FPR budget, we set the M3 threshold for each seed to the 476th smallest score among the 500 unmodified, unmarked calibration images. We retained that threshold across all 17 conditions within the run. We counted a detection only when the score exceeded the threshold. Each condition mean averages the five seed-specific rates.

| Condition | False positives / 2,500 | Mean FPR | True positives / 2,500 | Mean TPR |
|---|---:|---:|---:|---:|
| Unmodified | 146 | 5.84% | 2,500 | 100.00% |
| Additive noise, σ = 0.03 | 181 | 7.24% | 2,500 | 100.00% |
| Rotation, 10° | 8 | 0.32% | 131 | 5.24% |

The [operating map](supplement/operating_map_5pct.csv) covers all 17 conditions. Seven condition means exceeded the budget. Both the one-sided z test and the centered bootstrap supported an excess in four conditions after Holm adjustment. These were additive noise at σ = 0.03, 0.05 and 0.08 and blur followed by noise. We grouped all five seeds for each of the 500 held-out prompts and adjusted the 17 comparisons separately for each test and budget. These tests condition on the fitted thresholds. Failure to reject leaves budget compliance unresolved.

## Quick check

The following commands start at the repository root. The default check uses only the Python standard library (3.11 or later).

```sh
cd revised
python -s -B -X utf8 reproduce.py
```

The script verifies file hashes, the prompt partition, the seed assignments, the score grids and the numerical decisions in Figure 1. It recounts fixed-threshold decisions and computes direct bootstrap tails and paired photograph tests. It uses the recorded Monte Carlo counts and re-split frequencies. A successful run prints `PASS | quick | 35/85 above, 7/17 means above, 4 supported at 5%` and the output path.

## Full CPU replay

We used Python 3.12.10 on Windows. The commands below start in `revised/`. The [requirements](requirements.txt) cover the full replay. The [recorded package versions](cpu-recorded.txt) document the original CPU environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -s -B -X utf8 reproduce.py --mode full
```

**POSIX shell equivalent**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -s -B -X utf8 reproduce.py --mode full
```

Full replay repeats the statistical calculations, including the 20,000 bootstrap draws and prompt re-splits. It checks 44 reference CSV files and two independent seed-0 summaries, then redraws Figures 2 and 3. The seed-0 checks reuse observations from the same study. We used four OpenBLAS threads to preserve the summation order in the regeneration analysis.

The additional flag `--strict` requires byte equality for all 46 CSVs and both redrawn PDFs. Library versions, floating-point arithmetic and font rendering can affect byte equality. Without this flag, the general CSV comparison permits floating-point differences within a relative tolerance of 1e-12 or an absolute tolerance of 1e-14. It still checks labels, row order and counts. The matched analysis separately requires exact hashes for four reductions in both full modes. These are `external/e9.csv`, `external/e10.csv`, `external/e10_means.csv` and `learned/wam.csv` under `supplement/`. The report records the two PDF hash comparisons in both full modes.

## Results and correspondence to tables and figures

Each run creates a new directory under `results/`. The optional argument `--out my-check` specifies an unused path outside `supplement/` and `validation/`. The final `verification.json` records `status: PASS` only after all required checks succeed. A failed check returns a nonzero exit code. Full replay also saves the recalculated CSVs in `recomputed/`.

| Study item | Output within a run | Evidence |
|---|---|---|
| Tables 1–2 | `tables/table01.csv`, `tables/table02.csv` | Ordered [processing conditions](supplement/inputs/attacks.json), calibration ranks and unmodified rates |
| Table 3 | `tables/table03.csv`, `tables/table03_counts_and_changes.csv` | M1, M2 and M3 rates, counts and changes relative to unmodified inputs |
| Table 4 | `tables/table04.csv`, `tables/table04_sensitivity.csv` | Three budgets, Holm-adjusted tests, simulated tails, plus-one estimates and direct summation |
| Tables 5–6 | `tables/table05.csv`, `tables/table06.csv` | Processing order and calibration-set size |
| Table 7 | `tables/table07.csv` | MS-COCO counts, Wilson intervals and four Holm-adjusted two-sided exact McNemar tests |
| Tables 8–9 | `tables/table08.csv`, `tables/table09.csv` | Inversion depth, key–mask contrasts and processing order |
| Table 10 | `tables/table10.csv` | Four detectors on the same unmarked images for seeds 0–2, with detector-specific marked images and thresholds |
| Figure 1 | [Stored score pairs](validation/example_scores.json) | The script checks the cutoff and eight decisions for held-out prompt 262, seed 0 |
| Figures 2–3 | `figures/primary_map.pdf`, `figures/ext_regen.pdf` | Five-seed operating map and exploratory regeneration analysis, in full mode |

The [table calculations](paper_tables.py) read the stored scores and resampling records for Tables 3, 4, 7 and 10. The [remaining table views](display_tables.py) use the recorded summaries in quick mode and the recalculated summaries in full mode. Columns ending in `_pct` give percentages. Columns ending in `_pp` give percentage points. The source files generally store rates as fractions.

At σ = 0.03, the FPR exceeded the 5% budget by 2.24 percentage points and the unmodified rate by 1.40 points. The pooled tests concern the comparison with the budget. In the secondary 1% analysis at σ = 0.05, the adjusted bootstrap p-value was 0.0512 by simulation and 0.04339 by direct summation. The [direct calculation](supplement/bootstrap_direct.csv) integrates over the empirical prompt distribution at the fitted thresholds. It changed no decisions at the primary 5% budget. A zero simulated tail count means no draws reached the boundary in 20,000 draws.

## Data and limits

- [Stored scores](supplement/scores/) include the 170,000 ROBIN score records in `main.csv`. In paired score files, `label` is 0 for an unmarked input and 1 for a marked input. Higher `score_z` values favor detection. The [plan](supplement/scores/plan.csv) identifies calibration and test prompts across seeds.
- [Numerical results](supplement/) include the [pooled tests](supplement/main/tests_pooled.csv), [matched detector counts](supplement/matched/by_seed.csv) and [regeneration results](supplement/external/e8.csv). The matched three-seed comparison is descriptive. We used five seeds for the primary ROBIN analysis.
- [Validation records](validation/) include selection plans, latent and regenerated image hashes, and the independent seed-0 summaries. We used prompt IDs for reanalysis. This release omits prompt text, images, model weights and image-generation code. It supports score reanalysis only. It cannot regenerate images or repeat model inference.
- The [source hashes](supplement/source_hashes.json) link the score files and validation records to the original run. Hashes for the original processing modules document provenance only. We recompute the two binary masks from their coordinates. The CPU replay cannot inspect omitted code or images.
- [SHA256SUMS](SHA256SUMS) covers the distributed files except itself. A [second manifest](supplement/SHA256SUMS) covers the analysis directory. Git preserves the recorded line endings under [the local attributes](.gitattributes). A checksum mismatch means a listed file is missing or differs from its recorded bytes.
