# Fixed-threshold verification results

[Study and reproduction instructions](../README.md) · [All table files](tables/)

We report the false-positive rate (FPR) on unmarked inputs and the true-positive rate (TPR) on marked inputs. We express rates in percent and differences in percentage points (pp). We use pointwise 95% confidence intervals (CIs) and report Holm-adjusted *p* values for the specified families of tests.

| Study component | Tables |
|:---|:---|
| Design | [1. Processing conditions](#table-1) · [2. Unmodified inputs](#table-2) |
| Five-seed ROBIN analysis | [3. Operating points](#table-3) · [4. Budget exceedances](#table-4) · [5. Crop and JPEG order](#table-5) · [6. Calibration size](#table-6) |
| Additional comparisons | [7. MS-COCO photographs](#table-7) · [8. Inversion depth](#table-8) · [9. Blur, noise and JPEG](#table-9) · [10. Four detectors](#table-10) |

## Table 1

**Processing conditions** · [Table 1 CSV](tables/table01.csv)

We applied each condition to matched images. We paired the crop offsets and Gaussian noise draws across labels. In composite sequences, we applied the operations from left to right, using JPEG quality 50 and noise standard deviation σ = 0.03 wherever applicable.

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

We expanded the 17 conditions into individual rows in the CSV. We recorded the number of stages and the ordered parameters for each condition.

## Table 2

**ROBIN on unmodified inputs** · [Table 2 CSV](tables/table02.csv)

We calibrated M3 separately for each of five generation seeds. For each budget α, we selected the *k*th smallest score from 500 unmodified, unmarked calibration images, with *k* = ⌈501(1 − α)⌉. We counted scores strictly above this threshold as positive. We held the threshold fixed across all 17 conditions within each run and evaluated 500 held-out prompts per class.

| Budget (%) | Rank *k* | Mean FPR (%) | FPR SD (pp) | Mean TPR (%) | Percentile (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 496 | 1.36 | 0.54 | 99.72 | 89.15 |
| 5 | 476 | 5.84 | 1.44 | 100.00 | 85.60 |
| 10 | 451 | 11.52 | 1.25 | 100.00 | 91.10 |

We summarized variation across seeds with the sample standard deviation (SD). For the percentile, we calculated the percentage of 2,000 alternative prompt splits with at most the observed false-positive count.

## Table 3

**ROBIN operating points across all 17 conditions** · [Table 3 CSV](tables/table03.csv) · [Counts and paired changes for all three rules](tables/table03_counts_and_changes.csv) · [Figure 2](figures/figure2.png)

We fitted M1 at the midpoint of the two class means and M2 at the first maximum of the descending rank scan for Youden’s index. We used both classes for M1 and M2. We applied a 5% FPR budget only to M3. We report **mean FPR / mean TPR (%)** in each method column.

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

We used the last three columns for M3. We counted seed-specific rates above 5% and measured how often the mean exceeded 5% across 1,000 re-splits. On the fixed split, we used **Both** for an excess supported by both adjusted prompt-level tests and **Neither** for an observed excess without support from either test. We used a dash for a mean at or below 5%.

## Table 4

**Observed exceedances and Holm-adjusted tests for M3** · [Table 4 CSV](tables/table04.csv) · [Bootstrap sensitivity for 51 budget and condition combinations](tables/table04_sensitivity.csv)

We tested each rate against its budget at a family-wise level of 0.05. We adjusted 85 one-sided binomial tests across condition–seed pairs. For the pooled means, we grouped observations by prompt and adjusted the one-sided *z* tests and centered bootstrap tests separately across 17 conditions. We repeated each adjustment for each budget.

| Budget (%) | Rates above / 85 | Means above / 17 | Binomial rejections / 85 | *z* rejections / 17 | Bootstrap rejections / 17 | Min. *p* (*z*) | Min. *p* (bootstrap) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 34 | 10 | 3 | 2 | 1 | 0.0021 | 0.0085 |
| 5 | 35 | 7 | 8 | 4 | 4 | 0.0002 | 0\* |
| 10 | 39 | 9 | 6 | 3 | 3 | 0.0002 | 0.0009 |

We recorded 0\* when none of 20,000 centered bootstrap draws reached the tail cutoff for noise at σ = 0.08. We interpret this entry as a limit of Monte Carlo resolution. We also summed the conditional bootstrap distribution directly. At the 1% budget, only noise at σ = 0.05 changed classification (adjusted *p* = 0.0512 by resampling and 0.04339 by direct summation). We obtained the same decisions by both calculations at the 5% and 10% budgets.

## Table 5

**Order of cropping and JPEG compression** · [Table 5 CSV](tables/table05.csv)

We subtracted the rate for JPEG → crop from the rate for crop → JPEG on the same images. We used paired differences within each prompt, calculated normal-approximation CIs and adjusted six two-sided tests together.

| Budget (%) | Rate | Difference (pp) | 95% CI (pp) | Holm *p* |
| ---: | :--- | ---: | ---: | ---: |
| 1 | FPR | +0.20 | [-0.103, 0.503] | 0.1964 |
| 1 | TPR | +6.44 | [5.029, 7.851] | &lt;0.0001 |
| 5 | FPR | +1.24 | [0.637, 1.843] | 0.0001 |
| 5 | TPR | +10.32 | [8.578, 12.062] | &lt;0.0001 |
| 10 | FPR | +2.36 | [1.438, 3.282] | &lt;0.0001 |
| 10 | TPR | +8.24 | [6.614, 9.866] | &lt;0.0001 |

At the 5% budget, we observed higher FPR and TPR when we cropped first. We measured mean FPRs below 5% for both orders (3.20% and 1.96%).

## Table 6

**Calibration sample size at the 5% budget** · [Table 6 CSV](tables/table06.csv)

For each seed and sample size, we drew 100 subsets from the original 500 unmarked calibration images without replacement within each draw. We kept the test set fixed. We averaged the FPR across the 17 conditions with equal weights for the mixed estimate.

| Calibration size *n* | Rank *k* | Unmodified FPR (%) | Within-seed SD range (pp) | Mixed FPR (%) |
| ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 3.47 | 2.46–3.43 | 2.76 |
| 50 | 49 | 4.42 | 2.43–3.29 | 3.45 |
| 100 | 96 | 5.66 | 1.79–2.95 | 4.39 |
| 200 | 191 | 5.75 | 0.70–1.90 | 4.48 |
| 500 | 476 | 5.84 | 0.00–0.00 | 4.55 |

We report the range of the five within-seed SDs for unmodified inputs. At *n* = 500, we reused the entire calibration pool in every draw. We therefore observed zero variation across draws within each seed.

## Table 7

**ROBIN on 1,000 unmarked MS-COCO photographs** · [Table 7 CSV](tables/table07.csv)

We applied the 5% M3 threshold from generation seed 0 to the same 1,000 photographs in six conditions. We calculated Wilson CIs and counted new and resolved false alarms relative to unmodified photographs. We used two-sided exact McNemar tests for the four noise-related comparisons and applied Holm adjustment across these four tests.

| Condition | False alarms | FPR (%) | 95% CI (%) | New / resolved | Holm *p* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Unmodified | 10 | 1.0 | [0.5, 1.8] | — | — |
| JPEG Q50 | 5 | 0.5 | [0.2, 1.2] | 2 / 7 | — |
| Noise 0.03 | 6 | 0.6 | [0.3, 1.3] | 2 / 6 | 0.8005 |
| Noise 0.05 | 5 | 0.5 | [0.2, 1.2] | 4 / 9 | 0.8005 |
| Noise 0.08 | 2 | 0.2 | [0.1, 0.7] | 1 / 9 | 0.0859 |
| Blur → noise | 9 | 0.9 | [0.5, 1.7] | 4 / 5 | 1.0000 |

We report JPEG Q50 descriptively. We found no significant paired change after adjustment. We evaluated false alarms only because we had no matched watermarked versions of these photographs.

## Table 8

**Inversion depth and detector key–mask pair** · [Table 8 CSV](tables/table08.csv)

We compared the ROBIN and Tree-Ring key–mask pairs at 15 and 50 inversion updates on the same unmarked images from three seeds. We calibrated a separate threshold for each seed, depth and pair at the 5% budget. We report each **change in FPR in pp (Holm-adjusted *p*)** for three noise levels and for blur followed by noise at σ = 0.03.

**Changes from unmodified controls.** We adjusted these 16 tests together.

| Readout | σ = 0.03 | σ = 0.05 | σ = 0.08 | Blur → noise |
| :--- | ---: | ---: | ---: | ---: |
| ROBIN, 15 | +1.40 (0.0734) | +2.53 (0.0008) | +2.07 (0.0106) | +2.13 (0.0035) |
| ROBIN, 50 | -1.20 (0.2444) | -1.87 (0.0127) | -3.53 (&lt;0.0001) | -1.20 (0.2444) |
| Tree-Ring, 15 | -0.13 (1.0000) | -0.27 (1.0000) | +0.80 (1.0000) | -2.20 (0.0092) |
| Tree-Ring, 50 | -1.93 (0.0079) | -2.13 (0.0079) | -3.00 (0.0001) | -2.53 (0.0007) |

**Differences between changes.** We applied a separate adjustment to these 20 tests. For the interaction, we subtracted the ROBIN depth contrast from the Tree-Ring depth contrast.

| Contrast | σ = 0.03 | σ = 0.05 | σ = 0.08 | Blur → noise |
| :--- | ---: | ---: | ---: | ---: |
| ROBIN, 50 − 15 | -2.60 (0.0027) | -4.40 (&lt;0.0001) | -5.60 (&lt;0.0001) | -3.33 (&lt;0.0001) |
| Tree-Ring, 50 − 15 | -1.80 (0.2465) | -1.87 (0.3943) | -3.80 (0.0026) | -0.33 (1.0000) |
| Tree-Ring − ROBIN, 15 | -1.53 (0.5146) | -2.80 (0.0139) | -1.27 (1.0000) | -4.33 (&lt;0.0001) |
| Tree-Ring − ROBIN, 50 | -0.73 (1.0000) | -0.27 (1.0000) | +0.53 (1.0000) | -1.33 (0.6674) |
| Interaction | +0.80 (1.0000) | +2.53 (0.1940) | +1.80 (0.7556) | +3.00 (0.0796) |

At σ = 0.08, we observed opposite FPR changes for the ROBIN key–mask pair at the two depths. We found no significant interaction after adjustment. We cannot infer the mechanism of missed detections on marked images from these comparisons.

## Table 9

**Order of blur and noise, followed by JPEG compression** · [Table 9 CSV](tables/table09.csv)

We reversed blur → noise to noise → blur with the same noise draw (σ = 0.03) and blur radius (1.0 pixel). We then added JPEG Q50 to noise → blur. We evaluated ROBIN across five seeds at the 5% budget and adjusted four paired tests together.

| Contrast | Rate | From (%) | To (%) | Change (pp) | 95% CI (pp) | Holm *p* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Reverse order | FPR | 8.16 | 4.36 | -3.80 | [-4.68, -2.92] | &lt;0.0001 |
| Reverse order | TPR | 99.92 | 99.84 | -0.08 | [-0.19, 0.03] | 0.1569 |
| Add JPEG | FPR | 4.36 | 1.76 | -2.60 | [-3.39, -1.81] | &lt;0.0001 |
| Add JPEG | TPR | 99.84 | 97.12 | -2.72 | [-3.48, -1.96] | &lt;0.0001 |

For the TPR order contrast, we recorded two losses and no gains across 500 prompt clusters. We interpret the normal approximation cautiously because only two clusters changed.

## Table 10

**Four detectors on the same test prompts** · [Table 10 CSV](tables/table10.csv)

We calibrated each detector separately on the same 500 unmodified negatives per seed at the 5% budget. We used seeds 0, 1 and 2 and evaluated 500 held-out prompts per class per seed. We report **mean FPR / mean TPR (%)**. We used detector-specific marked images, so we interpret TPR as a joint measure of embedding and detection.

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

We used three seeds for this descriptive comparison and five seeds for the primary ROBIN estimates in [Table 3](#table-3). We kept all three seeds together for each prompt in 20,000 bootstrap resamples at the fitted thresholds.

[Study and reproduction instructions](../README.md) · [All table files](tables/)
