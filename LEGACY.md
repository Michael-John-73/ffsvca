# Archived run with overlapping latent seeds

This page documents the earlier experiment. We repeated the study with a distinct initial seed for every prompt and generation run. The [current results](README.md) and [CPU analysis](revised/README.md) use only the new scores. Experiment codes and figure numbers on this page refer to the archived run.

How often does a watermark detector raise a false alarm after post-processing? We calibrated the [ROBIN detector](https://arxiv.org/abs/2411.03862) on unmodified, unmarked images from Stable Diffusion 2.1-base. We then held each threshold fixed and measured the false-positive rate (FPR) and true-positive rate (TPR) under 17 conditions.

At a **5% FPR budget**, mean FPR was **3.60%** and mean TPR was **99.92%** on unmodified test images. Four noise-related conditions produced mean FPRs above 5%. After we accounted for the shared prompts and adjusted for multiple testing, none of these excesses reached statistical significance. Rotation had a different effect. Mean TPR fell to **3.56%** while mean FPR fell to **0.20%**.

[Protocol](#protocol) · [Results](#results) · [Detector comparisons](#detector-comparisons) · [Reproduction](#reproduction)

## Protocol

For each of five generation seeds (0–4), we generated 1,000 matched pairs using the same [synthetic English prompts](outputs_p3/prompts/prompt_list.csv). Each pair shares a prompt and an initial latent. We used a single prompt partition (`split_seed=42`) across seeds, with 500 prompts for calibration and 500 for testing. Each condition therefore has 500 test images per class and seed.

We used the initial latent seed argument `i + s` for prompt index `i` and generation seed `s`, and a separate post-processing seed `1,000,000 × s + i`. The 5,000 pairs used 1,004 distinct initial seed arguments. Within each seed, the calibration and test sets were disjoint. Across seeds, 938 arguments occurred in both sets. Of the 2,500 test pairs, 2,314 shared an argument with a different calibration prompt in another seed. A shared seed argument does not imply identical images.

[![ROBIN image pair, Fourier keys, scores and decisions for seed 4 and prompt 262](docs/figures/fig1.jpg)](docs/figures/fig1.jpg)

**Figure 1. ROBIN verification for seed 4, prompt 262.** Panel A shows the matched pair and two Fourier keys on a common scale. We used only the ROBIN key for this pair. The Tree-Ring key belongs to the separate seed-0 comparison (E10). Panel B shows four decisions. Rotation lowered the marked image's score to −52.73, below the threshold of approximately −49.15. Panel C summarizes calibration and testing for seed 4.

We embedded the key after 35 of 50 forward updates. With an empty prompt, we used the latent after 15 DDIM inversion updates on a 50-step schedule. The score `z(x) = −d(x)` uses the mean absolute difference between the recovered Fourier coefficients and the key on channel 3 within the ring `5 < r ≤ 15`. We classified an image as watermarked only when **z > τ**, using unrounded values.

| Rule | Calibration data under `none` | How we set the threshold for each seed |
|---|---|---|
| M1 · Midpoint | Both classes | We averaged the two class means. |
| M2 · ROC | Both classes | We sorted scores in descending order and took the score at the first maximum of cumulative Youden’s J (TPR − FPR), including the current observation. |
| M3 · Split conformal | Non-watermarked images | We took the kth smallest score, where `k = ⌈(n + 1)(1 − α)⌉`. For `k = n + 1` we set τ to +∞. |

Only M3 targets a specified budget. At α = 0.05 and n = 500, the threshold is the 476th smallest score. If the calibration scores and a new unmodified unmarked score are exchangeable, the marginal probability of a false positive is at most α. The bound does not extend to a particular calibration draw or to post-processed inputs.

## Results

### Unmodified images (E1)

The table gives means ± standard deviations across five seeds. The mean area under the ROC curve was 0.9998.

| Method | α | FPR | TPR |
|---|---|---|---|
| M1 | any | 0.0008 ± 0.0011 | 0.9844 ± 0.0038 |
| M2 | any | 0.0024 ± 0.0036 | 0.9912 ± 0.0018 |
| M3 | 0.01 | 0.0060 ± 0.0065 | 0.9968 ± 0.0023 |
| M3 | 0.05 | 0.0360 ± 0.0049 | 0.9992 ± 0.0018 |
| M3 | 0.10 | 0.0876 ± 0.0151 | 0.9996 ± 0.0009 |

Across 2,000 new partitions of the same prompts, mean M3 FPR averaged 0.00996, 0.0498 and 0.0998 at α = 0.01, 0.05 and 0.10, respectively. The fractions of re-splits with at most the observed false-positive count were **11.15%, 2.50% and 15.70%**. At 5%, 44 re-splits yielded fewer than 90 false positives and six tied at 90. We include every tie in the [inclusive counts](outputs_p3/metrics/s1_split_check.txt).

### Operating range (E2, E5 and E6)

[![ROBIN M3 false-positive and true-positive rates across 17 conditions](docs/figures/fig2.png)](docs/figures/fig2.png)

**Figure 2. ROBIN operating range at α = 0.05.** Large markers show five-seed means. Small markers and grey lines show individual values and their ranges. Diamonds identify mean FPR estimates above 5%. The FPR and TPR axes span 0–8% and 0–100%, respectively.

The [manifest](outputs_p3/manifests/attack_manifest.json) defines `none` as the stored image without further processing. JPEG suffixes give quality. Noise suffixes 001, 003, 005 and 008 correspond to Gaussian noise with σ = 0.01, 0.03, 0.05 and 0.08. We used Gaussian blur with radius 1.0, a 10° rotation and a random resized crop with area fraction and aspect ratio both set to 0.80. The implementation uses the blur radius and ignores the manifest field `kernel=5`. Composite stages run from left to right, using JPEG quality 50 and σ = 0.03 where applicable.

The rate columns show mean **proportions** across seeds. Bold values exceed the M3 budget. The last column counts the seeds with M3 FPR above 5% for each condition.

| Condition | M1 FPR | M1 TPR | M2 FPR | M2 TPR | M3 FPR | M3 TPR | Seeds > 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.0008 | 0.9844 | 0.0024 | 0.9912 | 0.0360 | 0.9992 | 0 |
| `jpeg_q30` | 0.0032 | 0.8420 | 0.0060 | 0.8912 | 0.0288 | 0.9880 | 0 |
| `jpeg_q50` | 0.0016 | 0.9104 | 0.0016 | 0.9456 | 0.0156 | 0.9956 | 0 |
| `jpeg_q70` | 0.0004 | 0.9748 | 0.0004 | 0.9864 | 0.0268 | 0.9980 | 0 |
| `jpeg_q90` | 0.0008 | 0.9856 | 0.0032 | 0.9904 | 0.0344 | 0.9996 | 0 |
| `blurring` | 0.0012 | 0.9820 | 0.0028 | 0.9884 | 0.0336 | 0.9988 | 0 |
| `noise_s001` | 0.0000 | 0.9832 | 0.0008 | 0.9896 | 0.0376 | 0.9996 | 0 |
| `noise_s003` | 0.0000 | 0.9724 | 0.0012 | 0.9864 | **0.0532** | 0.9992 | 3 |
| `noise_s005` | 0.0004 | 0.9440 | 0.0028 | 0.9704 | **0.0632** | 0.9984 | 5 |
| `noise_s008` | 0.0008 | 0.8332 | 0.0032 | 0.8924 | **0.0608** | 0.9948 | 5 |
| `rotation` | 0.0000 | 0.0004 | 0.0004 | 0.0008 | 0.0020 | 0.0356 | 0 |
| `cropping` | 0.0008 | 0.1136 | 0.0008 | 0.2108 | 0.0336 | 0.6700 | 0 |
| `jpeg+cropping` | 0.0008 | 0.0112 | 0.0016 | 0.0340 | 0.0148 | 0.3228 | 0 |
| `cropping+jpeg` | 0.0008 | 0.0268 | 0.0020 | 0.0608 | 0.0236 | 0.4248 | 0 |
| `blurring+noise` | 0.0000 | 0.9320 | 0.0024 | 0.9656 | **0.0676** | 0.9976 | 5 |
| `rotation+cropping+jpeg` | 0.0004 | 0.0004 | 0.0008 | 0.0012 | 0.0088 | 0.0248 | 0 |
| `noise+blurring+jpeg` | 0.0000 | 0.7796 | 0.0000 | 0.8340 | 0.0108 | 0.9676 | 0 |

- **False alarms.** Of the 85 condition–seed observations, 18 exceeded the budget. All 18 involved blur followed by noise or additive noise at σ = 0.03, 0.05 or 0.08. We counted 4, 3, 4, 3 and 4 such conditions for M3 in seeds 0–4 (3.6 ± 0.5). Neither baseline exceeded 5% in any condition or seed.
- **Detection sensitivity.** JPEG compression followed by cropping reduced M3 TPR to 32.28%. Reversing the order gave 42.48%. Rotation followed by cropping and JPEG compression gave the lowest TPR, 2.48%.
- **Threshold trade-offs.** With cropping, mean TPR was 11.36%, 21.08% and 67.00% for M1, M2 and M3 at the 5% budget. The corresponding FPRs were 0.08%, 0.08% and 3.36%. These operating points do not establish superiority at matched FPR.
- **Uncertainty.** Seven one-sided exact binomial tests yielded unadjusted p ≤ 0.05. None survived Holm or Benjamini–Hochberg adjustment across 85 tests. Because the seeds share prompts, we also pooled observations by test prompt. Neither the cluster-robust z test nor the prompt bootstrap detected a significant excess after Holm adjustment across 17 conditions at the 0.05 level. For `blurring+noise`, the raw z-test p-value was 0.00504 and the adjusted value was 0.0857. These tests address excess over the budget. A nonsignificant result does not establish compliance.
- **Partition sensitivity.** The four above-budget means recurred in 96.3–99.9% of 1,000 re-splits of the same scores. These re-splits reuse the original images.

### Pooled tests and sensitivity to shared initial seeds

We tested for excess over the budget using 500 test prompts as clusters. We held calibration fixed and applied Holm adjustment to all 17 conditions separately for each test and budget. Each row below reports adjusted p-values. Full results cover the [1%](outputs_p3/metrics/pooled_cluster_test_alpha0.01.csv), [5%](outputs_p3/metrics/pooled_cluster_test_alpha0.05.csv) and [10%](outputs_p3/metrics/pooled_cluster_test_alpha0.1.csv) budgets.

| Budget | Condition | Prompt z | Prompt bootstrap | Exploratory two-way z |
|---|---|---:|---:|---:|
| 5% | `blurring+noise` | 0.0857 | 0.1156 | 0.0801 |
| 5% | `noise_s003` | 1.0000 | 1.0000 | 1.0000 |
| 5% | `noise_s005` | 0.3908 | 0.4632 | 0.3666 |
| 5% | `noise_s008` | 0.7352 | 0.8805 | 0.6971 |
| 10% | `blurring+noise` | 0.0096 | 0.0170 | 0.0104 |
| 10% | `noise_s003` | 0.6508 | 0.7000 | 0.6705 |
| 10% | `noise_s005` | 0.0458 | 0.0645 | 0.0522 |
| 10% | `noise_s008` | 0.0259 | 0.0392 | 0.0284 |

For each of 20,000 bootstrap draws we resampled the 500 prompts with replacement. With observed count X, bootstrap count X* and 2,500 decisions, we counted X* ≥ 2X − 2,500α. Integer comparisons include exact ties. For blur followed by noise at 5%, 136 draws met the criterion, giving p = 0.00680 before adjustment.

We also clustered by both prompt and initial latent seed argument. We summed the two cluster variance estimates and subtracted the intersection component, using G/(G−1) for each component with G groups. This sensitivity analysis concerns the test decisions. Dependence between calibration and test scores across seeds can remain. At 5%, none of the three cluster-based analyses detected a significant pooled excess after Holm adjustment. At 10%, the conclusion for σ = 0.05 depended on the test. The [analysis code](scripts_p3/26_pooled_cluster_test.py) retains the independent binomial calculation as a reference only. Script 21 reports historical diagnostics under independence. We use script 26 for pooled inference.

### Calibration size (E4)

We drew 100 calibration subsamples per size and seed. At α = 0.05, M3 gave the following mean FPRs pooled across all 17 conditions.

| Calibration images per seed | 30 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|
| Mean FPR | 2.29% | 2.69% | 3.47% | 3.37% | 3.24% |

### MS-COCO photographs (E7)

We applied each seed-0 M3 threshold to the same 1,000 COCO val2017 photographs before and after JPEG compression. Parentheses give 95% Wilson intervals.

| α | False positives | Unmodified FPR | Absolute deviation from α | False positives at Q50 | JPEG Q50 FPR |
|---|---:|---|---:|---:|---|
| 0.01 | 3 | 0.003 (0.001–0.009) | 0.007 | 2 | 0.002 (0.001–0.007) |
| 0.05 | 8 | 0.008 (0.004–0.016) | 0.042 | 5 | 0.005 (0.002–0.012) |
| 0.10 | 29 | 0.029 (0.020–0.041) | 0.071 | 11 | 0.011 (0.006–0.020) |

### Image-to-image regeneration (E8)

We regenerated both images in each of 200 seed-0 pairs. We used a substitute prompt from the Gustavosta test split for each pair, held it fixed across labels and strengths and drew noise once per image and strength without setting a regeneration seed. The stored scores reproduce the estimates. Exact reconstruction of these images is unavailable. We excluded the 106 source pairs that overlapped with calibration. We evaluated the same 94 held-out pairs at each strength using the original seed-0 M3 threshold.

[![Detection and false-positive rates with Wilson intervals for 94 held-out pairs](docs/figures/fig3.png)](docs/figures/fig3.png)

**Figure 3. Regeneration of the 94 held-out pairs.** Points and whiskers give rates and pointwise 95% Wilson intervals. The dashed line marks the 5% FPR budget. ΔFPR is the signed difference from that budget in percentage points.

| Strength | True positives | TPR (95% CI) | False positives | Control FPR (95% CI) | ΔFPR (percentage points) |
|---|---:|---|---:|---|---:|
| 0.2 | 85 | 90.4% (82.8–94.9%) | 7 | 7.4% (3.7–14.6%) | +2.4 |
| 0.3 | 74 | 78.7% (69.4–85.8%) | 8 | 8.5% (4.4–15.9%) | +3.5 |
| 0.5 | 34 | 36.2% (27.2–46.2%) | 9 | 9.6% (5.1–17.2%) | +4.6 |

### Unmodified score distributions

[![Distributions of unmodified ROBIN calibration and test scores](docs/figures/fig4.png)](docs/figures/fig4.png)

**Figure 4. Unmodified ROBIN scores from the main experiment.** Each distribution contains 2,500 scores pooled over five seeds in 45 shared bins. The unmarked calibration and test distributions largely overlap.

## Detector comparisons

We calibrated each detector separately using M3 at α = 0.05. Both comparisons use generation seed 0 only.

### DWT-DCT-SVD (E9)

We embedded a 64-bit key in the unmarked images using the `dwtDctSvd` method in `invisible-watermark`. The center crop retained 75% of each side, followed by bicubic resizing. ROBIN used a different crop, so the two cropping TPRs are not directly comparable.

| Condition | FPR (95% Wilson CI) | TPR (95% Wilson CI) |
|---|---|---|
| Unmodified | 0.030 (0.018–0.049) | 1.000 (0.992–1.000) |
| JPEG Q50 | 0.038 (0.024–0.059) | 0.736 (0.696–0.773) |
| Center crop | 0.042 (0.028–0.063) | 0.004 (0.001–0.014) |

### Tree-Ring (E10)

[![Seed-0 FPR for ROBIN and Tree-Ring under additive Gaussian noise](docs/figures/fig5.png)](docs/figures/fig5.png)

**Figure 5. Additive noise on the same 500 unmarked test images.** The zero-noise point represents the unmodified control. Both detectors gave 4.2% FPR at σ = 0.01. At higher tested levels, FPR rose above the unmodified value for ROBIN and fell below it for Tree-Ring.

Tree-Ring achieved 99.4% TPR and an AUC of 0.9991 on unmodified test inputs. We measured Tree-Ring FPR across [all 17 conditions](outputs_p3/treering/metrics/treering_fpr.csv). We did not measure Tree-Ring TPR after post-processing. The selected rows below give 95% Wilson intervals for FPR. KS is the two-sample Kolmogorov–Smirnov distance from the unmodified score distribution over all 1,000 unmarked images. P(exc.) is the fraction of 1,000 re-splits with FPR above 5%.

| Condition | ROBIN FPR (95% CI) | KS | P(exc.) | Tree-Ring FPR (95% CI) | KS | P(exc.) |
|---|---|---:|---:|---|---:|---:|
| `none` | 0.038 (0.024–0.059) | 0.000 | 0.453 | 0.052 (0.036–0.075) | 0.000 | 0.424 |
| `noise_s001` | 0.042 (0.028–0.063) | 0.032 | 0.168 | 0.042 (0.028–0.063) | 0.060 | 0.173 |
| `noise_s003` | 0.060 (0.042–0.084) | 0.038 | 0.811 | 0.030 (0.018–0.049) | 0.076 | 0.048 |
| `noise_s005` | 0.064 (0.046–0.089) | 0.058 | 0.940 | 0.026 (0.015–0.044) | 0.090 | 0.002 |
| `noise_s008` | 0.068 (0.049–0.094) | 0.082 | 0.960 | 0.022 (0.012–0.039) | 0.125 | 0.003 |
| `rotation` | 0.002 (0.000–0.011) | 0.251 | 0.000 | 0.024 (0.014–0.041) | 0.139 | 0.000 |
| `blurring+noise` | 0.066 (0.047–0.091) | 0.045 | 0.964 | 0.028 (0.017–0.046) | 0.127 | 0.021 |

The comparison cannot isolate the effects of the key, mask or detection step. The operating range describes the tested checkpoint, backbone, prompts and fixed, non-adaptive processing conditions. It does not certify robustness outside these settings.

## Reproduction

### Recomputing results from stored scores

[Commit 841b1e6](https://github.com/Michael-John-73/ffsvca/commit/841b1e6) contains the [per-image scores](outputs_p3/scores/) for the main experiment, COCO and regeneration, along with the [prompt splits](outputs_p3/splits/). These files support recomputation without image generation. The commands below use the repository root as the working directory and write results under `outputs_p3/`. Rerunning them can replace existing result files.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
python scripts_p3/06_compute_thresholds.py
python scripts_p3/07_eval_e1_threshold_comparison.py
python scripts_p3/08_eval_e2_fpr_drift.py
python scripts_p3/10_eval_e4_calibration_size.py
python scripts_p3/11_eval_failure_conditions.py
python scripts_p3/12_compute_ci.py
python scripts_p3/08c_eval_coco_real_fpr.py --attacks none jpeg_q50
python scripts_p3/08d_eval_adaptive_regen.py
python scripts_p3/28_e8_test_sources.py --root outputs_p3
python scripts_p3/15_make_paper_tables.py
python scripts_p3/16_make_paper_figures.py
python scripts_p3/17_run_quality_checks.py --root outputs_p3
python scripts_p3/19_s1_split_check.py --root outputs_p3
python scripts_p3/20_s1_e2_resplit.py --root outputs_p3
python scripts_p3/26_pooled_cluster_test.py --root outputs_p3
python scripts_p3/29_verify_reported_results.py --root outputs_p3
```

The condition table uses the `all` rows of `e2_fpr_drift.csv` for means and the individual seed rows for exceedance counts. For Figure 3, we used `subset=test_half` and `alpha=0.05` in `e8_adaptive_regen_test_sources.csv`. We retain the full 200-source aggregation separately.

The [verification script](scripts_p3/29_verify_reported_results.py) independently checks the main rates, E8 counts, re-split ranks, bootstrap tails and adjusted tests from the stored data. It requires NumPy, pandas and SciPy. No image generation or GPU is needed for this check.

### Experiment files

All scripts reside in [scripts_p3/](scripts_p3/). Output paths below are relative to [outputs_p3/](outputs_p3/) unless specified otherwise. E6 summarizes the severity levels in E2. We did not assign an experiment to E3.

| Step | Script(s) | Output |
|---|---|---|
| Prompts / manifest | `01_build_prompt_list.py`, `02_build_attack_manifest.py` | prompt list, manifest |
| Paired generation (CUDA) | `gen_pairs_cuda.py` | unmarked + ROBIN images per seed |
| Scoring (CUDA) | `03_score_attacks_cuda.py` (+ `_attack_scoring_common.py`), `04_parse_score_dump.py` | `scores_raw.csv` (170,000 items) |
| Split / thresholds | `05_make_splits.py`, `06_compute_thresholds.py` | calibration/test split, M1–M3 thresholds |
| E1 threshold comparison | `07_eval_e1_threshold_comparison.py` | `metrics/e1_*.csv` |
| E2/E6 FPR/TPR drift, severity | `08_eval_e2_fpr_drift.py` | `metrics/e2_fpr_drift.csv` |
| E4 calibration size | `10_eval_e4_calibration_size.py` | `metrics/e4_calibration_size.csv` |
| E5 failure conditions | `11_eval_failure_conditions.py` | `metrics/e5_failure_conditions.csv` |
| E7 MS-COCO real images | `score_coco_real.py`, `08c_eval_coco_real_fpr.py` | `metrics/e7_coco_real_fpr.csv` |
| E8 img2img regeneration | `score_adaptive_regen.py`, `08d_eval_adaptive_regen.py` (all 200 sources), `28_e8_test_sources.py` (94 held-out sources, Figure 3) | `metrics/e8_adaptive_regen.csv`, `metrics/e8_adaptive_regen_test_sources.*` |
| E9 DWT-DCT-SVD | `score_dwtdctsvd.py`, `08e_eval_dwtdctsvd_comparator.py` | `outputs_p3_appd/` |
| E10 Tree-Ring | `gen_treering_cuda.py`, `score_treering_cuda.py`, `22_treering_pilot_check.py` (ROBIN reproduction check), `23_treering_fpr.py` | `treering/metrics/` |
| Bootstrap CIs | `12_compute_ci.py` | `metrics/ci_bootstrap.csv` |
| Re-split, KS and multiplicity analyses | `19_s1_split_check.py`, `20_s1_e2_resplit.py`, `21_reviewer_local_bundle.py` | `metrics/s1_*`, `metrics/reviewer_local_bundle*` |
| Pooled prompt tests and two-way sensitivity | `26_pooled_cluster_test.py` | `metrics/pooled_cluster_test*` |
| Earlier tables and figures, quality checks | `15_make_paper_tables.py`, `16_make_paper_figures.py`, `25_make_flow_figure.py`, `17_run_quality_checks.py` | `tables/`, `figures/` |

### Regenerating images and comparator scores

We used `sd2-community/stable-diffusion-2-1-base` in fp16 with DPM-Solver++ multistep, 50 steps and guidance 7.5. The main run used an NVIDIA RTX 4090 (24 GB) and batch size 34. The main scoring log identifies Python 3.10. For E10, scoring resumed under Python 3.11 after 166 prompts in the Python 3.10 run. The setup specifies PyTorch 2.3.1 with CUDA 12.1, torchvision 0.18.1 and diffusers 0.27.2. A separate check recorded PyTorch 2.2.0 with CUDA 12.1 and diffusers 0.27.2. We cannot link that check to every run. The requirements file records installation settings, and the original environments are only partially documented. The generation scripts expect a separate `robin_official/` directory alongside the repository, including `optim_utils.py`, `inverse_stable_diffusion.py` and `ckpts/optimized_r5_15_step10.pt`. We do not redistribute the ROBIN code, checkpoint or image collections. We make the main-run images available through the corresponding author on reasonable request.

| Experiment | Additional inputs and generation details |
|---|---|
| Main experiment | For prompt index i and generation seed s, we initialized each pair with seed i + s. We used the same crop and noise draws for both images of the pair. The five runs contain 10,000 images in total. |
| E7 | We shuffled COCO val2017 with seed 0 and used the first 1,000 photographs. Image-level scoring requires a separate copy of this dataset. |
| E8 | For source indices 0–199 we used the corresponding test prompts from `Gustavosta/Stable-Diffusion-Prompts` for img2img. We did not set an explicit noise seed. The stored `regen_scores.csv` supports exact recalculation of reported rates, but we cannot reconstruct the exact regenerated images. |
| E9 | We used seed-0 unmarked images and `invisible-watermark`. |
| E10 | We reused the seed-0 prompts and initial latents, injecting the Tree-Ring key at the initial latent on channel 3 (complex injection, radius 10, key seed 999999). |

We provide aggregate comparator metrics. Recomputing E9 and E10 from individual images requires separate scoring runs. Scripts 22 and 23 refer to the original `sd21_results/outputs_p3/` directory layout.

### Figure and table versions

The [five images above](docs/figures/) show the archived results. The original [plot files](outputs_p3/figures/) and [CSV tables](outputs_p3/tables/) retain their earlier filenames and numbering. Scripts 15 and 16 generate the earlier tables and plots. The supporting scatterplot uses 85 condition–seed points per method, and the COCO plot includes the unmodified and JPEG Q50 measurements. The E8 table and both diagnostic plots use only the 94 held-out sources. Script 16 saves [pointwise Wilson intervals](outputs_p3/figures/fig6_adaptive_regen_test_half_alpha0_05.png) separately from the script 28 plot. In [the operating-range summary](outputs_p3/metrics/operating_range_summary.csv), 67 of 85 condition–seed observations and 13 of 17 condition means were within the 5% budget. Script 15 also reconstructs `final_summary.csv` with one row per seed, method, budget and condition (765 individual rows and 153 aggregate rows). The aggregate rows describe the same observations and do not enter the denominator of 85.

Script 25 creates the earlier `fig0_flow` example with the first seed-0 test pair. It reads the prompts, manifest, scores, splits, E2 metrics, thresholds from script 06, the regenerated image pair and the ROBIN checkpoint through the paths `IMG`, `R` and `CKPT`. Figure 1 above uses seed 4 and prompt 262. Script 28 retains the earlier `fig6_adaptive_regen_alpha0` filename for the analysis in Figure 3.
