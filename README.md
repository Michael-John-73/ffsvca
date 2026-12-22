# A Fixed-FPR Security Verification Protocol and Operating-Range Map for Inversion-Based Diffusion Watermark Detectors

[Reproduction](#reproduction) · [Dataset and source code](#dataset-and-source-code) · [Figure 1](#verification-protocol) · [Figure 2](#operating-points) · [Figure 3](#photographs-and-regeneration) · [Four detectors](#four-detectors) · [All tables](docs/TABLES.md)

We asked whether a threshold calibrated on unmodified images still limits false alarms and preserves watermark detection after processing. We studied ROBIN over five generation seeds, 1,000 matched image pairs per seed and 17 conditions. We calibrated a separate threshold for each seed and kept it fixed across conditions.

**At the 5% false-positive rate (FPR) budget**, we observed a mean FPR above 5% in seven conditions. We found statistical support for four noise-related excesses with both Holm-adjusted tests. After a 10° rotation, we measured a decrease in the true-positive rate (TPR) from 100% to 5.24% and a decrease in FPR from 5.84% to 0.32%.

## Reproduction

We provide our [complete repository as a ZIP](https://github.com/Michael-John-73/ffsvca/archive/refs/heads/main.zip), including the inputs, code, results, figures, tables and dependency files. We run all commands below from the extracted folder containing `verify.py`. For a Git checkout we use the following commands.

```sh
git clone https://github.com/Michael-John-73/ffsvca.git
cd ffsvca
```

### Quick check

We verify the package, original scores, seed assignments, Figure 1 decisions, paired counts and all ten numerical tables with the Python standard library. We use Python 3.11 or later for this step. We need no GPU, model weights or external photographs for score analysis.

```sh
python -s -B -X utf8 verify.py
```

### Full CPU analysis

We tested a fresh virtual environment on Windows with **Python 3.12.10**. We use [one CPU dependency list](revised/requirements.txt) through the [root requirements file](requirements.txt). We provide [the complete tested package versions](docs/cpu-tested.txt) and the [original CPU environment record](revised/cpu-recorded.txt).

| Package | Version in our clean installation |
|---|---|
| NumPy | 1.26.4 |
| SciPy | 1.11.4 |
| pandas | 2.3.3 |
| Matplotlib | 3.9.2 |
| Pillow | 13.0.0 |

**Windows PowerShell**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -s -B -X utf8 verify.py --full
```

**POSIX shell**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -s -B -X utf8 verify.py --full
```

We recalculate 46 CSV files, including the 20,000-draw bootstrap analysis, and redraw Figures 2 and 3. We use `--strict` in place of `--full` for byte comparisons with the archived CSVs, table files and both redrawn PDFs. We describe numerical tolerances, machine-dependent rendering and the underlying entry point in the [CPU guide](revised/README.md).

```powershell
.\.venv\Scripts\python.exe -s -B -X utf8 verify.py --strict
```

### Expected results

We write a new directory under `results/` for each run. We check the final `PASS | Tables 1-10 and both supporting CSVs` line and a zero exit code. We use `--out` with an unused directory to choose a specific destination.

| Output | Expected contents |
|---|---|
| `verification.json` | `status = PASS`, `above_seed = 35`, `above_mean = 7`, four supported conditions and `table_count = 10` |
| `tables/` | Tables 1–10 and two supporting CSVs |
| `operating_map_5pct.csv` | Counts, rates, paired changes and Holm-adjusted decisions for all 17 conditions |
| `recomputed/` | 46 recalculated CSV files in full and strict modes |
| `figures/` | `primary_map.pdf` and `ext_regen.pdf` in full and strict modes |

### Optional image generation

We provide our [generation and scoring source](generation/src/), [26 package pins](generation/environment/requirements.txt), [model identifiers and hashes](generation/environment/study.json) and [Windows setup and execution procedure](generation/README.md). We used an NVIDIA GeForce RTX 5080, CUDA 12.8, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and diffusers 0.31.0. We use a separate environment for this workflow.

```sh
python -s -B -X utf8 generation/fresh_run.py
```

With this command we verify only the distributed inputs and modules. We check the local model and photograph files with the [external asset preflight](generation/README.md#3-external-data-and-model-preflight). We start a new experiment only with `--execute`. We verified the input hashes on the study machine. We have not repeated the entire GPU experiment with this launcher.

We include a [ROBIN inference adapter](generation/prepare_robin.py) and [setup instructions](generation/README.md#preparing-the-inference-code). We checked the reconstructed functions against our study code. We require the original ROBIN checkpoint for new images. We do not distribute that key, third-party code, model weights, source photographs or the raw image bank. We reproduce all ten tables and both quantitative figures from the included scores alone.

## Dataset and source code

We publish the [data dictionary](docs/DATA.md) with file schemas, join keys, seeds and sample sizes. We use `verify.py` as our common entry point. We retain `revised/` as the path we cite in the paper.

| Material | Files | Scope |
|---|---|---|
| Inputs | [Prompts](generation/inputs/prompts.csv) · [Split](generation/inputs/calibration_ids.json) · [Operations](generation/inputs/attacks.json) | 1,000 prompts, 500 calibration IDs and 17 conditions |
| Primary experiment | [Plan](revised/supplement/scores/plan.csv) · [ROBIN](revised/supplement/scores/main.csv) · [Thresholds](revised/supplement/main/thresholds.csv) | 5,000 prompt–seed pairs and 170,000 scores |
| Matched comparison | [Tree-Ring](revised/supplement/scores/tree.csv) · [DWT-DCT-SVD](revised/supplement/scores/matched/dwt.csv) · [WAM-MIT](revised/supplement/scores/matched/wam.csv) | 102,000 scores per comparator |
| Additional tests | [Depth](revised/supplement/scores/probe.csv) · [Processing order](revised/supplement/scores/bridge.csv) · [Photographs](revised/supplement/scores/coco.csv) · [Regeneration](revised/supplement/scores/regen.csv) | Paired comparisons and separate controls |
| CPU source | [Runner](revised/reproduce.py) · [Analysis](revised/supplement/src/) · [Tables](revised/display_tables.py) · [Figures](revised/figures.py) | Score verification and statistical analysis |
| Generation source | [Workflow](generation/fresh_run.py) · [Scoring](generation/src/engine.py) · [Setup](generation/README.md) · [Versions](generation/environment/requirements.txt) | Optional model inference and image generation |
| Reference outputs | [Figures](docs/figures/) · [Tables](docs/tables/) · [Checksums](SHA256SUMS) | Three manuscript figures, ten tables and two supporting CSVs |

## Verification protocol

We generated the control, ROBIN and Tree-Ring images below from the same held-out prompt and initial latent draw. We used seed 0 and prompt 262, “a studio photograph of a vase of flowers in the fog, with a cool color palette.” We display both Fourier keys on a common scale. We read ROBIN after 15 inversion updates and Tree-Ring after 50 on a 50-step schedule.

[![Figure 1. Matched flower-vase images, ROBIN and Tree-Ring Fourier keys, and four paired ROBIN decisions](docs/figures/figure1.png)](docs/figures/figure1.png)

**Figure 1.** We compared the unmarked control and the ROBIN image against the same cutoff of approximately −49.474. We used the unrounded values for the [decisions](revised/validation/example_scores.json). We can verify these decisions from the scores alone. To regenerate the images and keys, we use the [Figure 1 source](generation/example_from_fresh.py) after a new model run.

### Processing conditions

[Table 1](docs/TABLES.md#table-1) · [CSV](docs/tables/table01.csv)

| Operation | Conditions | Settings or sequence |
| :--- | ---: | :--- |
| Unmodified | 1 | Stored JPEG at quality 75 without further processing |
| JPEG | 4 | Recompression at quality 30, 50, 70 or 90 |
| Gaussian noise | 4 | σ = 0.01, 0.03, 0.05 or 0.08 relative to the full pixel range |
| Rotation | 1 | 10° counterclockwise, nearest-neighbor interpolation, zero fill |
| Crop | 1 | Random horizontal offset, 410 × 512 crop, bilinear resize to 512 × 512 |
| Blur | 1 | Pillow Gaussian blur with radius 1.0 pixel |
| Two operations | 3 | JPEG → crop, crop → JPEG, blur → noise |
| Three operations | 2 | Rotation → crop → JPEG, noise → blur → JPEG |

We assigned a distinct initial seed to each of the 5,000 prompt–seed pairs. We used the same 500 test prompts per class in every run. We applied each composite from left to right, using JPEG quality 50 and noise σ = 0.03 where applicable.

### Threshold calibration

We fitted M1 at the midpoint of the two class means and M2 at the first maximum of the rank scan for Youden’s index. For M3, we used the split-conformal rank `k = ceil((n + 1) × (1 − α))` among unmodified, unmarked calibration scores. At `n = 500` and `α = 0.05`, we selected the 476th smallest score. We counted a detection only for `score_z > threshold`. We report the mean of five separately calibrated runs.

[Table 2](docs/TABLES.md#table-2) · [CSV](docs/tables/table02.csv)

| Budget (%) | Rank *k* | Mean FPR (%) | FPR SD (pp) | Mean TPR (%) | Percentile (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 496 | 1.36 | 0.54 | 99.72 | 89.15 |
| 5 | 476 | 5.84 | 1.44 | 100.00 | 85.60 |
| 10 | 451 | 11.52 | 1.25 | 100.00 | 91.10 |

We report the sample standard deviation (SD) across seeds in percentage points (pp). We calculated the percentile across 2,000 re-splits as the percentage with at most the observed number of false positives.

## Operating points

[![Figure 2. Mean false-positive and true-positive rates and seed ranges across the 17 processing conditions](docs/figures/figure2.png)](docs/figures/figure2.png)

**Figure 2.** We display individual seeds with small markers and their range with horizontal lines. We use large markers for means and diamonds for mean FPR above the 5% budget. We use separate scales for FPR and TPR.

[Table 3](docs/TABLES.md#table-3) · [CSV](docs/tables/table03.csv) · [Counts and changes](docs/tables/table03_counts_and_changes.csv)

We report **FPR / TPR (%)** in the M1–M3 columns. We use the final three columns for M3. We count seeds above 5%, report the frequency of mean exceedances across 1,000 re-splits, and distinguish support from both tests, neither test or a mean at or below budget (—).

| Condition | M1 | M2 | M3 | Seeds > 5% | Re-splits > 5% | Support |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Unmodified | 0.12 / 98.52 | 0.40 / 99.00 | 5.84 / 100.00 | 3/5 | 44.8% | Neither |
| JPEG Q30 | 0.44 / 85.12 | 0.80 / 88.48 | 3.20 / 98.88 | 0/5 | 0.0% | — |
| JPEG Q50 | 0.12 / 91.48 | 0.28 / 93.88 | 3.20 / 99.56 | 0/5 | 0.0% | — |
| JPEG Q70 | 0.12 / 97.28 | 0.28 / 98.20 | 4.36 / 100.00 | 1/5 | 3.3% | — |
| JPEG Q90 | 0.08 / 98.40 | 0.28 / 99.08 | 6.12 / 99.96 | 3/5 | 48.5% | Neither |
| Blur | 0.08 / 98.12 | 0.20 / 98.60 | 5.00 / 99.96 | 3/5 | 16.0% | — |
| Noise 0.01 | 0.00 / 98.12 | 0.24 / 99.00 | 5.16 / 100.00 | 3/5 | 25.9% | Neither |
| Noise 0.03 | 0.04 / 97.64 | 0.36 / 98.76 | 7.24 / 100.00 | 5/5 | 96.6% | Both |
| Noise 0.05 | 0.12 / 94.20 | 0.36 / 96.44 | 8.16 / 99.88 | 5/5 | 99.7% | Both |
| Noise 0.08 | 0.08 / 82.96 | 0.16 / 88.20 | 8.00 / 99.40 | 5/5 | 98.8% | Both |
| Rotation | 0.04 / 0.00 | 0.08 / 0.12 | 0.32 / 5.24 | 0/5 | 0.0% | — |
| Crop | 0.16 / 12.68 | 0.28 / 19.84 | 4.64 / 71.36 | 2/5 | 4.3% | — |
| JPEG → crop | 0.20 / 1.48 | 0.32 / 3.60 | 1.96 / 38.56 | 0/5 | 0.0% | — |
| Crop → JPEG | 0.16 / 3.12 | 0.32 / 5.80 | 3.20 / 48.88 | 0/5 | 0.0% | — |
| Blur → noise | 0.08 / 94.12 | 0.48 / 96.16 | 8.16 / 99.92 | 5/5 | 99.7% | Both |
| Rotation → crop → JPEG | 0.04 / 0.00 | 0.16 / 0.12 | 0.96 / 4.00 | 0/5 | 0.0% | — |
| Noise → blur → JPEG | 0.00 / 77.28 | 0.04 / 81.76 | 1.76 / 97.12 | 0/5 | 0.0% | — |

### Statistical evidence

[Table 4](docs/TABLES.md#table-4) · [CSV](docs/tables/table04.csv) · [Simulation sensitivity](docs/tables/table04_sensitivity.csv)

| Budget (%) | Rates above / 85 | Means above / 17 | Binomial rejections / 85 | *z* rejections / 17 | Bootstrap rejections / 17 | Min. *p* (*z*) | Min. *p* (bootstrap) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 34 | 10 | 3 | 2 | 1 | 0.0021 | 0.0085 |
| 5 | 35 | 7 | 8 | 4 | 4 | 0.0002 | 0\* |
| 10 | 39 | 9 | 6 | 3 | 3 | 0.0002 | 0.0009 |

We tested the mean FPR against the budget. We clustered by prompt across five seeds and adjusted the one-sided *z* tests and centered bootstrap tests separately over the 17 conditions. We treated the 85 seed-specific binomial tests as a separate family. We use 0\* to indicate zero qualifying draws in 20,000 simulations. At the 1% budget and σ = 0.05, we obtained adjusted bootstrap *p* values of 0.0512 by simulation and 0.04339 by direct summation. We observed no change in the 5% decisions.

### Processing order

[Table 5](docs/TABLES.md#table-5) · [CSV](docs/tables/table05.csv)

| Budget (%) | Rate | Difference (pp) | 95% CI (pp) | Holm *p* |
| ---: | :--- | ---: | ---: | ---: |
| 1 | FPR | +0.20 | [-0.103, 0.503] | 0.1964 |
| 1 | TPR | +6.44 | [5.029, 7.851] | &lt;0.0001 |
| 5 | FPR | +1.24 | [0.637, 1.843] | 0.0001 |
| 5 | TPR | +10.32 | [8.578, 12.062] | &lt;0.0001 |
| 10 | FPR | +2.36 | [1.438, 3.282] | &lt;0.0001 |
| 10 | TPR | +8.24 | [6.614, 9.866] | &lt;0.0001 |

We subtracted JPEG → crop from crop → JPEG. At 5%, we measured higher FPR and TPR with cropping first, while both mean FPRs remained below budget. We report pointwise 95% confidence intervals (CIs) and adjusted the six tests together.

### Calibration size

[Table 6](docs/TABLES.md#table-6) · [CSV](docs/tables/table06.csv)

| Calibration size *n* | Rank *k* | Unmodified FPR (%) | Within-seed SD range (pp) | Mixed FPR (%) |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 3.47 | 2.46–3.43 | 2.76 |
| 50 | 49 | 4.42 | 2.43–3.29 | 3.45 |
| 100 | 96 | 5.66 | 1.79–2.95 | 4.39 |
| 200 | 191 | 5.75 | 0.70–1.90 | 4.48 |
| 500 | 476 | 5.84 | 0.00–0.00 | 4.55 |

We used 100 draws per calibration size and seed, keeping test prompts fixed. We report the range of within-seed SDs. At 500 we reused each complete calibration pool. We averaged the 17 conditions equally for the mixed estimate.

In a [separate sensitivity analysis](revised/supplement/main/mitigation.csv), we chose the largest calibration threshold across the 17 known conditions for each seed. We reduced observed mean exceedances from seven to one. We also observed a reduction in mean TPR from 80.16% to 77.13%.

## Photographs and regeneration

[Table 7](docs/TABLES.md#table-7) · [CSV](docs/tables/table07.csv)

| Condition | False alarms | FPR (%) | 95% CI (%) | New / resolved | Holm *p* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unmodified | 10 | 1.0 | [0.5, 1.8] | — | — |
| JPEG Q50 | 5 | 0.5 | [0.2, 1.2] | 2 / 7 | — |
| Noise 0.03 | 6 | 0.6 | [0.3, 1.3] | 2 / 6 | 0.8005 |
| Noise 0.05 | 5 | 0.5 | [0.2, 1.2] | 4 / 9 | 0.8005 |
| Noise 0.08 | 2 | 0.2 | [0.1, 0.7] | 1 / 9 | 0.0859 |
| Blur → noise | 9 | 0.9 | [0.5, 1.7] | 4 / 5 | 1.0000 |

We applied the seed-0 ROBIN threshold to 1,000 unmarked MS-COCO photographs. We calculated pointwise Wilson intervals and paired McNemar tests. We found no significant change in any of the four noise-related comparisons after Holm adjustment.

[![Figure 3. ROBIN false-positive and true-positive rates before regeneration and at strengths 0.2, 0.3 and 0.5](docs/figures/figure3.png)](docs/figures/figure3.png)

**Figure 3.** We used the original prompts for 200 held-out prompt IDs, three seeds and two draws per source and strength. We present [pointwise 95% intervals](revised/supplement/external/e8.csv) from 2,000 prompt resamples. We omitted the source TPR interval because we detected all 600 marked sources in every resample.

| Regeneration strength | Denoising updates | False positives | True positives | FPR (%) | TPR (%) |
|---|---:|---:|---:|---:|---:|
| Original source | — | 49 / 600 | 600 / 600 | 8.2 | 100.0 |
| 0.2 | 10 | 130 / 1,200 | 1,180 / 1,200 | 10.8 | 98.3 |
| 0.3 | 15 | 122 / 1,200 | 962 / 1,200 | 10.2 | 80.2 |
| 0.5 | 25 | 149 / 1,200 | 462 / 1,200 | 12.4 | 38.5 |

## Inversion depth and processing order

[Table 8](docs/TABLES.md#table-8) · [CSV](docs/tables/table08.csv)

We tested the same unmarked inputs with both key–mask pairs after 15 and 50 inversion updates. We calibrated each combination separately for each seed. We give FPR changes in percentage points with Holm-adjusted *p* values in parentheses.

| Readout | σ = 0.03 | σ = 0.05 | σ = 0.08 | Blur → noise |
| :--- | ---: | ---: | ---: | ---: |
| ROBIN, 15 | +1.40 (0.0734) | +2.53 (0.0008) | +2.07 (0.0106) | +2.13 (0.0035) |
| ROBIN, 50 | -1.20 (0.2444) | -1.87 (0.0127) | -3.53 (&lt;0.0001) | -1.20 (0.2444) |
| Tree-Ring, 15 | -0.13 (1.0000) | -0.27 (1.0000) | +0.80 (1.0000) | -2.20 (0.0092) |
| Tree-Ring, 50 | -1.93 (0.0079) | -2.13 (0.0079) | -3.00 (0.0001) | -2.53 (0.0007) |

We adjusted the four readouts under four conditions as one family of 16 tests. We evaluated the depth, key–mask and interaction contrasts in a separate family of 20 tests.

| Contrast | σ = 0.03 | σ = 0.05 | σ = 0.08 | Blur → noise |
| :--- | ---: | ---: | ---: | ---: |
| ROBIN, 50 − 15 | -2.60 (0.0027) | -4.40 (&lt;0.0001) | -5.60 (&lt;0.0001) | -3.33 (&lt;0.0001) |
| Tree-Ring, 50 − 15 | -1.80 (0.2465) | -1.87 (0.3943) | -3.80 (0.0026) | -0.33 (1.0000) |
| Tree-Ring − ROBIN, 15 | -1.53 (0.5146) | -2.80 (0.0139) | -1.27 (1.0000) | -4.33 (&lt;0.0001) |
| Tree-Ring − ROBIN, 50 | -0.73 (1.0000) | -0.27 (1.0000) | +0.53 (1.0000) | -1.33 (0.6674) |
| Interaction | +0.80 (1.0000) | +2.53 (0.1940) | +1.80 (0.7556) | +3.00 (0.0796) |

At σ = 0.08, we measured a 2.07 pp increase in ROBIN FPR after 15 inversion updates and a 3.53 pp decrease after 50. We found no significant interaction after adjustment. We cannot infer a mechanism for missed detections on marked images from this experiment.

[Table 9](docs/TABLES.md#table-9) · [CSV](docs/tables/table09.csv)

| Contrast | Rate | From (%) | To (%) | Change (pp) | 95% CI (pp) | Holm *p* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Reverse order | FPR | 8.16 | 4.36 | -3.80 | [-4.68, -2.92] | &lt;0.0001 |
| Reverse order | TPR | 99.92 | 99.84 | -0.08 | [-0.19, 0.03] | 0.1569 |
| Add JPEG | FPR | 4.36 | 1.76 | -2.60 | [-3.39, -1.81] | &lt;0.0001 |
| Add JPEG | TPR | 99.84 | 97.12 | -2.72 | [-3.48, -1.96] | &lt;0.0001 |

We reversed blur → noise to noise → blur while holding the noise draw and blur radius fixed. We then added JPEG Q50 to noise → blur. We interpret the TPR order comparison cautiously because we observed changes in only two of 500 prompt clusters.

## Four detectors

[Table 10](docs/TABLES.md#table-10) · [CSV](docs/tables/table10.csv) · [Per-seed counts](revised/supplement/matched/by_seed.csv)

We used **three seeds** for this descriptive comparison. We calibrated each detector on the same 500 unmarked images per seed. We evaluated detector-specific marked images. We report **FPR / TPR (%)** for each detector.

| Condition | ROBIN | Tree-Ring | DWT-DCT-SVD | WAM-MIT |
| :--- | ---: | ---: | ---: | ---: |
| Unmodified | 6.20 / 100.00 | 5.67 / 99.07 | 4.33 / 100.00 | 4.67 / 100.00 |
| JPEG Q30 | 3.13 / 99.07 | 2.60 / 91.13 | 0.87 / 19.73 | 14.93 / 99.60 |
| JPEG Q50 | 3.47 / 99.53 | 3.20 / 96.67 | 3.33 / 74.27 | 9.27 / 100.00 |
| JPEG Q70 | 4.67 / 100.00 | 4.20 / 98.93 | 3.33 / 99.67 | 5.47 / 100.00 |
| JPEG Q90 | 6.80 / 99.93 | 5.73 / 99.07 | 4.47 / 99.53 | 5.27 / 100.00 |
| Blur | 5.67 / 100.00 | 3.73 / 98.53 | 4.27 / 100.00 | 5.47 / 100.00 |
| Noise 0.01 | 5.07 / 100.00 | 4.53 / 98.87 | 4.87 / 100.00 | 1.73 / 100.00 |
| Noise 0.03 | 7.60 / 100.00 | 3.73 / 97.80 | 4.07 / 99.87 | 1.33 / 100.00 |
| Noise 0.05 | 8.73 / 99.87 | 3.53 / 96.33 | 3.87 / 99.00 | 1.33 / 100.00 |
| Noise 0.08 | 8.27 / 99.40 | 2.67 / 92.00 | 3.87 / 92.47 | 2.47 / 100.00 |
| Rotation | 0.47 / 5.80 | 2.67 / 44.93 | 1.00 / 62.07 | 3.33 / 99.93 |
| Crop | 4.67 / 72.93 | 3.93 / 54.33 | 3.20 / 17.47 | 4.27 / 100.00 |
| JPEG → crop | 1.93 / 40.60 | 2.60 / 35.60 | 3.67 / 7.00 | 8.67 / 99.93 |
| Crop → JPEG | 3.13 / 49.60 | 3.73 / 40.67 | 2.73 / 7.87 | 7.87 / 99.87 |
| Blur → noise | 8.33 / 99.87 | 3.13 / 95.93 | 4.07 / 99.93 | 1.53 / 100.00 |
| Rotation → crop → JPEG | 0.80 / 4.53 | 2.13 / 11.13 | 2.47 / 4.20 | 8.40 / 88.27 |
| Noise → blur → JPEG | 2.00 / 97.80 | 2.87 / 93.67 | 3.20 / 82.53 | 11.67 / 99.93 |

At σ = 0.08 we measured opposite mean FPR changes for ROBIN and Tree-Ring. We did not observe the same direction in every seed. We restrict our primary conclusions to the tested ROBIN checkpoint and processing conditions.

## Experiment history

We repeated the experiments after finding overlapping initial seed arguments in our [earlier implementation](https://github.com/Michael-John-73/ffsvca/tree/ce38145b37a7825cfd00928cabdfe3ae35dd837e). We kept the prompt partition, assigned a distinct initial latent seed to every prompt–run pair and excluded all earlier images and scores. We use only the current experiment in the tables, figures and reproduction commands above.
