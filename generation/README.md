# Regenerating the images and scores

We provide two ways to examine our results. We [recalculate Tables 1–10 and redraw Figures 2 and 3 from the stored scores](../revised/README.md) on the CPU. Here we describe the separate procedure we use to generate a **new** set of images and scores on Windows. We use the same ROBIN checkpoint with either our original local modules or a reconstruction of the inference functions. We require the checkpoint separately. We cannot verify a public download for it.

We verified the package and the external inputs on the study machine. We have not installed the complete environment on another machine or repeated GPU generation with this public launcher.

## 1. Check of the distributed files

We run all examples from the repository root in PowerShell. We start with a read-only check using the Python standard library.

```powershell
python -s -B -X utf8 generation/fresh_run.py
```

We expect `PASS | package`. We verify the input hashes and compile the local source in memory. We neither load a model nor create an output directory at this stage. We check external assets separately in step 3.

| Material | How we use it |
|---|---|
| [Prompts](inputs/prompts.csv) and [calibration IDs](inputs/calibration_ids.json) | We use 1,000 distinct prompts and retain the same 500 calibration and 500 test prompts for all five seeds. We order the unpadded decimal IDs lexicographically before the seed-42 permutation. |
| [Processing recipes](inputs/attacks.json) and [COCO IDs](inputs/coco_ids.json) | We apply 17 main conditions and identify the same 1,000 unmarked photographs. |
| [Study record](environment/study.json) | We record the original source and input hashes, Python and hardware configuration, model identifiers and file hashes. |
| [Public file hashes](environment/release.json) | We identify the edited public modules and the common input files separately from the original source hashes. We retain the original name `review_checks.py` in the historical record and use `bootstrap_checks.py` in the release. |
| [Generation modules](src/) and [shared analysis modules](../revised/supplement/src/) | We assemble seven dedicated modules and five shared modules in the new workspace. We include the analysis of the new scores and omit project-specific manuscript generation. |

## 2. Separate environment for generation

We used 64-bit Windows 11, Python 3.12.10, an NVIDIA GeForce RTX 5080, driver 610.88, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128. We used the CUDA 12.8 build, deterministic cuDNN and no cuDNN benchmarking. We use Windows file locks and check for `nvidia-smi` on the search path. We keep this environment separate from the CPU replay environment.

We provide [26 version pins](environment/requirements.txt) for the model run, WAM data imports and figure reconstruction. We use a separate virtual environment and install the two CUDA wheels first. We use the Python 3.12.10 interpreter on PATH. We show the setup commands separately from our verified preflight.

```powershell
python --version
python -m venv .venv-generation
$py = ".\.venv-generation\Scripts\python.exe"
& $py --version
& $py -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 torchvision==0.26.0+cu128
& $py -m pip install -r generation/environment/requirements.txt
& $py -m pip check
```

We also supply the [163 installed distributions](environment/recorded-versions.txt) for provenance. We observed three dependency warnings on the original shared host. We found a missing `python-magic` requirement for `augly`, an `fsspec` version outside the range declared by `datasets` and a `timm` version different from the one declared by `videoseal`. We exclude unrelated host packages from the installation list and allow pip to resolve the transitive `fsspec` dependency. We have not verified the availability of every pinned wheel on a fresh host.

## 3. External data and model preflight

We use trusted local copies of the assets below. We provide project links and the [recorded SHA-256 values](environment/study.json). We omit third-party source files, checkpoints and photographs. We check file contents before starting generation. We cannot reconstruct missing external files from their hashes.

| Option | Materials we used |
|---|---|
| `--robin` | We used [ROBIN](https://github.com/Hannah1102/ROBIN) with `inverse_stable_diffusion.py`, `optim_utils.py`, `stable_diffusion_robin.py` and `ckpts/optimized_r5_15_step10.pt`. We validate either complete set of three modules and the same checkpoint in both generation modes. |
| `--model` | We used 13 files from the [Stable Diffusion 2.1-base mirror](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955) at revision `4e63672c03103b6c636b8fb4119ba982469b2955`, including the fp16 weights. We point this argument to the directory containing `model_index.json`. |
| `--coco` | We used the [MS-COCO 2017 validation set](https://cocodataset.org/#download) with 5,000 JPEG files. We shuffle the sorted file list with seed 0 and verify the first 1,000 IDs and their image digests. |
| `--wam-repo` | We used [Watermark Anything at 2c08af04](https://github.com/facebookresearch/watermark-anything/tree/2c08af04d037d5667c02f6ddebbda9ff04581c3e) with the Python modules, YAML configuration files and `checkpoints/params.json` listed in the study record. |
| `--wam-weights` | We used [WAM-MIT weights](https://dl.fbaipublicfiles.com/watermark_anything/wam_mit.pth) and verified their digest separately. |
| Python distribution | We used [invisible-watermark 0.2.0](https://pypi.org/project/invisible-watermark/0.2.0/) for DWT-DCT-SVD. We verify three implementation files in the installed distribution. |

### Preparing the inference code

We compared our local ROBIN modules with [upstream commit 6b2c2ddf](https://github.com/Hannah1102/ROBIN/tree/6b2c2ddf5e50d7d75c71a41c84a7781d2826be1f). We use this commit as a reconstruction base. We could not determine the historical checkout. We apply the [adapter](prepare_robin.py) to a clean checkout. We adapt the pipeline constructors and image processor import, compute the Fourier transform in single precision, cast the target to complex64 and restore the original latent dtype.

We matched the Python syntax trees of [42 function definitions](environment/inference.json) against the study modules, including generation, inversion, mask construction and injection. We found differences in seven unused routines for training, device selection, seeding, dataset loading, image processing and evaluation. We run our own processing and scoring functions in [engine.py](src/engine.py). We checked both source sets in preflight. We have not tested numerical equivalence on a new GPU run.

We prepare the following directories once, with Git available on the search path. We use a new output directory for the adapter. We skip the ROBIN checkout and adapter when we already have all three original modules. We use a Windows checkout with CRLF line endings for the 37 WAM source and configuration files.

```powershell
$assets = Join-Path $HOME "watermark-assets"
[System.IO.Directory]::CreateDirectory($assets) | Out-Null
$upstream = Join-Path $assets "robin-upstream"
$robin = Join-Path $assets "robin"
git clone --no-checkout https://github.com/Hannah1102/ROBIN.git $upstream
git -C $upstream checkout --detach 6b2c2ddf5e50d7d75c71a41c84a7781d2826be1f
& $py -s -B -X utf8 generation/prepare_robin.py --upstream $upstream --out $robin
$wam = Join-Path $assets "watermark-anything"
git clone --no-checkout https://github.com/facebookresearch/watermark-anything.git $wam
git -C $wam -c core.autocrlf=true checkout --detach 2c08af04d037d5667c02f6ddebbda9ff04581c3e
```

We place the previously optimized checkpoint in `robin/ckpts/optimized_r5_15_step10.pt` under `$assets`. We verify SHA-256 `b4e0f7b22f871b70e96c0d9ca6b7e9d86195d3d31ff0f7ca392494c9256b9fb7`. We do not recreate the key by training another model. Without this file we can verify the package and reproduce the score analysis, but we cannot regenerate the study images. We store the remaining external files in `sd21-base/`, `val2017/` and `wam_mit.pth` as shown below.

### Checking the local assets

We illustrate the local directory layout with `watermark-assets` under the user home directory. We assign a new workspace outside the repository and all external inputs, with an existing parent. We use a separate new directory for Figure 1.

```powershell
$assets = Join-Path $HOME "watermark-assets"
$work = Join-Path $HOME "watermark-run-01"
$robin = Join-Path $assets "robin"
$study = @(
    '--work', $work
    '--robin', $robin
    '--model', (Join-Path $assets "sd21-base")
    '--coco', (Join-Path $assets "val2017")
    '--wam-repo', (Join-Path $assets "watermark-anything")
    '--wam-weights', (Join-Path $assets "wam_mit.pth")
)
& $py -s -B -X utf8 generation/fresh_run.py @study
```

We expect `PASS | preflight` after checking Python, 24 package versions and the local asset hashes. We stop on a mismatch. We do not start CUDA, download weights or create a workspace during preflight. We assess GPU capacity and execution separately.

## 4. Optional GPU and CPU execution

We add `--execute` only for a new experiment. We repeat preflight before creating the workspace. We allocate storage for 13,000 generated JPEGs, intermediate records and all score grids. We conduct this stage on an available GPU and keep the later WAM-MIT and DWT-DCT-SVD analyses on the CPU.

```powershell
& $py -s -B -X utf8 generation/fresh_run.py @study --execute
```

1. We generate 5,000 matched ROBIN pairs and 3,000 Tree-Ring positives. We assign `100000000 + 1000000 * s + i` to seed `s` and prompt `i`. We verify 5,000 distinct latent tensors. We use 50 DPM-Solver++ updates at 512 × 512 pixels and store the initial JPEG at quality 75.
2. We use batches of 10 for generation and regeneration and batches of 20 for inversion. We score both key–mask pairs after 15 and 50 inversion updates on the same unmarked images. We evaluate the prescribed processing orders, photograph subset and 7,200 regeneration draws.
3. We calibrate one M3 threshold per detector, generation seed and budget. At 5% we use the 476th smallest of 500 unmodified negative scores. We retain that threshold across all 17 conditions and count a detection only for `z > τ`.
4. We compare four detectors on the same three seeds. We recompute WAM-MIT and DWT-DCT-SVD scores and check the shared seed-0 records. We then compute the conditional bootstrap tails and the five-seed ROBIN operating map from the new scores.

We store inputs, code, logs and measurements in `inputs/`, `src/`, `logs/` and `run/` under `$work`. We record progress in `run/progress.json`. We write the core checks to `run/verified.json` before the matched extension. For a complete run we also check the exit code and the following files.

| Output under `$work` | What we inspect |
|---|---|
| `run/plan.csv` and `run/latent_hashes.csv` | We compare the prompt partition, latent seed assignments and tensor digests. |
| `run/main.csv` and `run/tree.csv` | We expect 170,000 ROBIN and 102,000 Tree-Ring scores. |
| `run/results/matched/means.csv` | We inspect the three-seed comparisons across four detectors. |
| `run/results/operating_map_5pct.csv` and `run/results/bootstrap_direct.csv` | We inspect the 17 primary conditions and the direct bootstrap tail probabilities for the three budgets. |

We can restrict execution to the core stages with `--core-only`. In that mode we omit both WAM arguments, the matched comparison and the final two derived CSVs. We retain the seed-0 DWT-DCT-SVD comparison. We preserve partial files after a failure and select a new workspace for each subsequent launch.

## 5. Optional reconstruction of Figure 1

We use the same Python environment and ROBIN files after a successful core run. We call the CUDA routine for the Tree-Ring key and retrieve the three new JPEGs for seed 0 and held-out prompt 262. We use the original score precision for the decision table. We have not executed this optional reconstruction on a newly generated image bank.

```powershell
$fig = Join-Path $HOME "watermark-figure-01"
& $py -s -B -X utf8 generation/example_from_fresh.py --work $work --robin $robin --out $fig
```

We write `example.pdf`, `example.tex` and `example.json` to `$fig`. We include the [manuscript figure](../docs/figures/figure1.png) for comparison. We distinguish the fixed-sample [CPU checks](../revised/README.md) from fresh numerical results, which may vary across systems.
