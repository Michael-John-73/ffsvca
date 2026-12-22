# Data dictionary and analysis files

[Study and figures](../README.md) · [CPU reproduction](../revised/README.md) · [Image generation](../generation/README.md) · [Tables 1–10](TABLES.md)

We publish our prompt bank, split, processing parameters, per-image scores, paired comparisons and numerical results. We recorded the hashes of images and latent tensors for provenance. We omit the raw image bank, the MS-COCO photographs and external model weights. We use the stored scores to reproduce the reported measurements without loading any model.

## Inputs and pairing

| File | Records | Role in our study |
|---|---:|---|
| [Prompts](../generation/inputs/prompts.csv) | 1,000 | English prompts indexed by `prompt_id` |
| [Calibration IDs](../generation/inputs/calibration_ids.json) | 500 | Fixed calibration partition shared by all seeds |
| [Processing definitions](../generation/inputs/attacks.json) | 17 conditions | Operation order, parameters and budgets |
| [MS-COCO IDs](../generation/inputs/coco_ids.json) | 1,000 | Selected 2017 validation photographs |
| [Prompt and seed plan](../revised/supplement/scores/plan.csv) | 5,000 | One row per generation seed and prompt |
| [Latent hashes](../revised/validation/latent_hashes.csv) | 5,000 | Initial tensor identity for each pair |
| [Photograph plan](../revised/validation/coco_plan.csv) | 1,000 | Photograph IDs, noise seeds and image digests |
| [Regeneration plan](../revised/validation/regen_plan.csv) | 7,200 | Source identity, strength, repetition and random seed |
| [Regenerated image hashes](../revised/validation/regenerated_hashes.csv) | 7,200 | Output identity by regeneration draw |

We join a prompt to its scores using the integer value of `prompt_id`. For example, we use `000262` in the prompt file and `262` in the score files. We preserve leading zeros in MS-COCO image IDs.

We sorted the unpadded prompt IDs lexicographically, permuted the positions with NumPy `default_rng(42)` and reserved the first 500 for calibration. We used the complementary 500 prompts for testing. We stored the two partitions as `cal` and `test`. We assigned the following seeds to generation seed `s`, prompt `i`, source label `y`, strength index `k` and draw `r`.

```text
latent_seed = 100000000 + 1000000*s + i
attack_seed =  10000000 + 1000000*s + i
noise_seed  = 200000000 + (((s*1000 + i)*2 + y)*3 + k)*2 + r
```

We use `noise_seed` in the third line only for regeneration, with `k = 0, 1, 2` for strengths 0.2, 0.3 and 0.5 and `r = 0, 1`. For ordinary post-processing we seed cropping with `attack_seed` and additive noise with `attack_seed + 3`. We share the corresponding draws across both labels.

## Per-image score files

We publish every score file under [revised/supplement/scores/](../revised/supplement/scores/). We count records excluding the header. We use both calibration and test rows in the main and matched score grids.

| File | Rows | Observations |
|---|---:|---|
| [main.csv](../revised/supplement/scores/main.csv) | 170,000 | ROBIN, 5 seeds × 1,000 prompts × 2 labels × 17 conditions |
| [tree.csv](../revised/supplement/scores/tree.csv) | 102,000 | Tree-Ring, 3 seeds × 1,000 prompts × 2 labels × 17 conditions |
| [matched/dwt.csv](../revised/supplement/scores/matched/dwt.csv) | 102,000 | DWT-DCT-SVD, same three-seed design |
| [matched/wam.csv](../revised/supplement/scores/matched/wam.csv) | 102,000 | WAM-MIT, same three-seed design |
| [probe.csv](../revised/supplement/scores/probe.csv) | 51,000 | Four readouts per unmarked input, 3 seeds × 1,000 prompts × 17 conditions |
| [bridge.csv](../revised/supplement/scores/bridge.csv) | 10,000 | Additional noise → blur control for the paired comparisons in Table 9 |
| [coco.csv](../revised/supplement/scores/coco.csv) | 6,000 | 1,000 unmarked photographs × 6 conditions |
| [regen.csv](../revised/supplement/scores/regen.csv) | 7,200 | 3 seeds × 200 held-out prompts × 2 labels × 3 strengths × 2 draws |
| [e9.csv](../revised/supplement/scores/e9.csv) | 8,000 | DWT-DCT-SVD seed-0 check, including a separate central crop |
| [learned.csv](../revised/supplement/scores/learned.csv) | 12,000 | WAM-MIT seed-0 check under six conditions |

We use `seed, prompt_id, attack_id, label` to identify a row in the main grid. We encode unmarked inputs as `label=0` and marked inputs as `label=1`. We compare each unrounded `score_z` with the threshold for the same detector, seed and budget. We count a tie as negative. We keep `none` for the initial quality-75 JPEG before additional processing.

We read `rb15`, `tr15`, `rb50` and `tr50` as the two key–mask pairs at two inversion depths. We use one row per negative image and condition. We calibrate each readout separately. We identify photographs by `image_id, attack_id` and regeneration draws by `seed, prompt_id, label, strength, rep`. We use the seed-0 DWT-DCT-SVD and WAM-MIT files for [consistency checks](../revised/supplement/matched/validation.csv). We count overlapping observations only once.

## From scores to results

| Analysis | Source code | Saved results |
|---|---|---|
| M1, M2, M3 and calibration sensitivity | [analyse_main.py](../revised/supplement/src/analyse_main.py) | [Thresholds](../revised/supplement/main/thresholds.csv) · [Counts](../revised/supplement/main/rates_seed.csv) · [Rates](../revised/supplement/main/rates.csv) |
| Budget tests and simulation error | [bootstrap_checks.py](../revised/supplement/src/bootstrap_checks.py) | [Pooled tests](../revised/supplement/main/tests_pooled.csv) · [Direct tails](../revised/supplement/bootstrap_direct.csv) · [Operating map](../revised/supplement/operating_map_5pct.csv) |
| Order and alternative calibration | [secondary.py](../revised/supplement/src/secondary.py) | [Crop order](../revised/supplement/secondary/order.csv) · [Threshold comparison](../revised/supplement/main/mitigation.csv) |
| Photographs and regeneration | [external.py](../revised/supplement/src/external.py) · [early.py](../revised/supplement/src/early.py) | [Photographs](../revised/supplement/external/e7.csv) · [Regeneration](../revised/supplement/external/e8.csv) |
| Readout depth and added processing steps | [mechanism.py](../revised/supplement/src/mechanism.py) | [Depth contrasts](../revised/supplement/mechanism/probe_contrasts.csv) · [Order contrasts](../revised/supplement/mechanism/bridge_contrasts.csv) |
| Four detectors | [matched_analysis.py](../revised/supplement/src/matched_analysis.py) · [recount_matched.py](../revised/supplement/recount_matched.py) | [Per-seed rates](../revised/supplement/matched/by_seed.csv) · [Three-seed means](../revised/supplement/matched/means.csv) |
| Manuscript tables | [paper_tables.py](../revised/paper_tables.py) · [display_tables.py](../revised/display_tables.py) | [12 CSV files](tables/) |
| Figures | [Example](../generation/example_from_fresh.py) · [Operating points](../revised/figures.py) · [Regeneration](../revised/supplement/src/plot_regeneration.py) | [Figure 1](figures/figure1.png) · [Figure 2](figures/figure2.png) · [Figure 3](figures/figure3.png) |

We express rates as fractions in the score analysis and as percentages in columns ending in `_pct`. We express differences in percentage points in columns ending in `_pp`. We use a separate denominator for each label. At the 5% budget under noise with σ = 0.03, we counted 181 false positives among 2,500 unmarked test images. We obtained 7.24% FPR, 2.24 percentage points above budget and 1.40 points above our unmodified estimate of 5.84%.

## Provenance

We record the original input hashes in [source_hashes.json](../revised/supplement/source_hashes.json) and the model and software identities in [study.json](../generation/environment/study.json). We record the distributed source versions in [release.json](../generation/environment/release.json) and the repository-wide [SHA256SUMS](../SHA256SUMS). We preserve the original score files and class labels. We distinguish historical module hashes from the current source hashes after editing comments and separating the analysis and generation workflows.
