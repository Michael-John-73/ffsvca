# A Fixed-FPR Security Verification Protocol and Operating-Range Map for Inversion-Based Diffusion Watermark Detectors

We asked whether a watermark detector still limits false alarms and recognizes marked images after post-processing. We calibrated ROBIN on unmodified, unmarked images from Stable Diffusion 2.1-base. For each of five generation seeds, we held one threshold fixed across 17 conditions.

**At a 5% false-positive rate (FPR) budget**, the mean FPR exceeded 5% in seven conditions. Both Holm-adjusted tests supported an excess in four noise-related conditions. Rotation reduced the true-positive rate (TPR) from 100% to 5.24% while FPR fell to 0.32%.

[Reproduce the analysis](revised/README.md) · [Per-condition results](revised/supplement/operating_map_5pct.csv) · [Archived experiment](LEGACY.md)

## Operating points

![Mean FPR and TPR for ROBIN across seventeen conditions at a five percent FPR budget](docs/figures/revised_operating_map.png)

**Figure 2.** We show the two rates at the fitted thresholds for the same test prompts. An elevated FPR can lead a service to associate an unmarked image with a generator. A low FPR can coincide with a substantial loss of sensitivity.

| Processing sequence | Mean FPR (%) | Mean TPR (%) | Evidence of FPR above 5% |
|---|---:|---:|---|
| Unmodified | 5.84 | 100.00 | Observed only |
| JPEG Q30 | 3.20 | 98.88 | At or below budget |
| JPEG Q50 | 3.20 | 99.56 | At or below budget |
| JPEG Q70 | 4.36 | 100.00 | At or below budget |
| JPEG Q90 | 6.12 | 99.96 | Observed only |
| Blur | 5.00 | 99.96 | At or below budget |
| Noise σ = 0.01 | 5.16 | 100.00 | Observed only |
| Noise σ = 0.03 | 7.24 | 100.00 | Both tests |
| Noise σ = 0.05 | 8.16 | 99.88 | Both tests |
| Noise σ = 0.08 | 8.00 | 99.40 | Both tests |
| Rotation 10° | 0.32 | 5.24 | At or below budget |
| Crop | 4.64 | 71.36 | At or below budget |
| JPEG → crop | 1.96 | 38.56 | At or below budget |
| Crop → JPEG | 3.20 | 48.88 | At or below budget |
| Blur → noise | 8.16 | 99.92 | Both tests |
| Rotation → crop → JPEG | 0.96 | 4.00 | At or below budget |
| Noise → blur → JPEG | 1.76 | 97.12 | At or below budget |

We compared each mean FPR with the 5% budget using a one-sided prompt-level z-test and a centered bootstrap test. We held the fitted thresholds fixed and applied the Holm adjustment separately to the 17 conditions for each test. “Observed only” indicates that neither test supported the measured excess after adjustment. In total, 35 of the 85 condition–seed rates exceeded 5%.

We also compared decisions on the same images before and after processing. For example, at σ = 0.03 the mean FPR exceeded the budget by 2.24 percentage points and the unmodified rate by 1.40 points. Cropping before JPEG compression raised FPR by 1.24 percentage points and TPR by 10.32 points relative to JPEG first. Both mean FPRs remained below 5%.

## Calibration and scope

- We generated 1,000 matched pairs for each seed. The initial latent seed was `100000000 + 1000000 * s + i` for generation seed `s` and prompt index `i`. We used the same 500 calibration prompts and 500 test prompts across runs. The unmodified control is the JPEG stored at quality 75.
- For M3 at 5%, we used the 476th smallest of 500 unmodified negative scores per seed. We counted a detection only when the score strictly exceeded that threshold. The table averages rates across five runs. We did not pool the calibration scores across seeds.
- We compared ROBIN, Tree-Ring, DWT-DCT-SVD and WAM-MIT on the same unmarked images over three seeds. Each detector used its own marked images and thresholds. This comparison is descriptive.
- At σ = 0.08, the mean FPR for the same ROBIN key and mask rose at 15 inversion updates and fell at 50. We calibrated each depth separately. These negative-image comparisons cannot determine why a detector misses marked images.
- We tested 1,000 unmarked MS-COCO photographs at the threshold from seed 0. In a separate exploratory experiment, we regenerated images using their original prompts at strengths 0.2, 0.3 and 0.5. These correspond to 10, 15 and 25 denoising updates out of 50.

## CPU reproduction

The [analysis directory](revised/) contains the stored scores, numerical results, code and [environment instructions](revised/README.md). The quick check uses the Python 3.12 standard library. The full check recalculates 46 CSV files and redraws Figures 2 and 3. We use an isolated Python environment for the following commands.

```bash
cd revised
python -s -B -X utf8 reproduce.py
python -m pip install -r requirements.txt
python -s -B -X utf8 reproduce.py --mode full
```

We provide score-based reanalysis. Generating new images requires external assets, including the exact ROBIN checkpoint and three local source files. We could not verify the upstream commit of the local ROBIN implementation. This release excludes those files, model weights and source images.

## Version history

In the [earlier run](LEGACY.md), the seed expression `i + s` reused latent seed arguments across prompts and partitions. We repeated the experiments with distinct arguments for all 5,000 prompt–seed pairs. We excluded all earlier scores from the revised analysis. The root-level `scripts_p3/`, `outputs_p3/`, `outputs_p3_appd/` and `requirements.txt` document the earlier run.
