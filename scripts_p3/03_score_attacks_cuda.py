"""ROBIN inversion scores for matched image pairs on CUDA.

We processed the saved JPEGs for both labels under each of the 17 conditions.
Five seeds and 1,000 pairs per seed yielded 170,000 scores. We saved the
distances by seed and condition in
outputs_p3/scores/seed_N/<attack_id>/scores.json.

    python scripts_p3/03_score_attacks_cuda.py --gen_seed 0 --start 0 --end 1000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# We resolve the sibling robin_official directory relative to this script.
_ROBIN_DIR = str(Path(__file__).resolve().parents[2] / "robin_official")
sys.path.insert(0, _ROBIN_DIR)
from inverse_stable_diffusion import InversableStableDiffusionPipeline  # noqa: E402
from diffusers import DPMSolverMultistepScheduler  # noqa: E402
from optim_utils import get_watermarking_mask  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _attack_scoring_common import run_scoring_loop, WmArgs  # noqa: E402


class CudaRobinPipe:
    """CUDA adapter for the shared ROBIN inversion and scoring routines."""

    def __init__(self, model_id: str, device: str = "cuda", revision: str | None = None,
                 variant: str | None = "fp16"):
        scheduler = DPMSolverMultistepScheduler.from_pretrained(model_id, subfolder="scheduler")
        if not hasattr(scheduler, "final_alpha_cumprod"):
            scheduler.final_alpha_cumprod = torch.tensor(1.0)
        kwargs = dict(scheduler=scheduler, safety_checker=None, torch_dtype=torch.float16)
        if revision:
            kwargs["revision"] = revision
        if variant:
            kwargs["variant"] = variant
        try:
            self.pipe = InversableStableDiffusionPipeline.from_pretrained(model_id, **kwargs).to(device)
        except Exception:
            kwargs.pop("variant", None)
            self.pipe = InversableStableDiffusionPipeline.from_pretrained(model_id, **kwargs).to(device)
        self.device = device

    def get_text_embedding(self, prompt):
        return self.pipe.get_text_embedding(prompt)

    def get_random_latents(self):
        return self.pipe.get_random_latents()

    def get_image_latents(self, image, sample=False):
        image = image.to(device=self.device, dtype=self.pipe.text_encoder.dtype)
        return self.pipe.get_image_latents(image, sample=sample)

    def forward_diffusion(self, latents, text_embeddings, guidance_scale=1.0,
                          num_inference_steps=50, latents_b=None):
        return self.pipe.forward_diffusion(
            latents=latents, text_embeddings=text_embeddings,
            guidance_scale=guidance_scale, num_inference_steps=num_inference_steps,
            latents_b=latents_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_seed", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--clean_dir", type=Path, default=None)
    ap.add_argument("--wm_dir", type=Path, default=None)
    ap.add_argument("--wm_ckpt", default=str(Path(__file__).resolve().parents[2] / "robin_official" / "ckpts" / "optimized_r5_15_step10.pt"))
    ap.add_argument("--manifest", type=Path,
                    default=Path("outputs_p3/manifests/attack_manifest.json"))
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--num_inference_steps", type=int, default=50)
    # Default SD 2.1-base model repository
    ap.add_argument("--model_id", default="sd2-community/stable-diffusion-2-1-base")
    ap.add_argument("--revision", default=None)
    # We set half precision through torch_dtype.
    ap.add_argument("--variant", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoint_every", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=34,
                    help="Batch all pending (attack,label) variants of an image into groups of"
                         " this size per UNet forward pass (1 = old sequential behaviour).")
    args = ap.parse_args()

    if not torch.cuda.is_available() and args.device == "cuda":
        raise SystemExit("[03-cuda] CUDA not available on this machine; pass --device cpu to force CPU (slow).")

    # Deterministic cuDNN settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    gen_seed = args.gen_seed
    clean_dir = args.clean_dir or Path(f"outputs_p3/clean/seed_{gen_seed}")
    wm_dir = args.wm_dir or Path(f"outputs_p3/watermarked/seed_{gen_seed}")
    out_dir = args.out_dir or Path(f"outputs_p3/scores/seed_{gen_seed}")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    attacks = manifest["attacks"]

    pipe = CudaRobinPipe(args.model_id, device=args.device, revision=args.revision or None, variant=args.variant or None)
    ckpt = torch.load(args.wm_ckpt, map_location="cpu")
    opt_wm = ckpt["opt_wm"].to(torch.complex64).to(args.device)
    null_emb = pipe.get_text_embedding("")

    ref = pipe.get_random_latents()
    watermarking_mask = get_watermarking_mask(ref, WmArgs(), args.device)

    if args.batch_size > 1:
        from _attack_scoring_common import run_scoring_loop_batched
        run_scoring_loop_batched(
            pipe, opt_wm, watermarking_mask, null_emb, attacks,
            gen_seed=gen_seed, start=args.start, end=args.end,
            clean_dir=clean_dir, wm_dir=wm_dir, out_dir=out_dir,
            steps=args.steps, num_inference_steps=args.num_inference_steps,
            checkpoint_every=args.checkpoint_every, batch_size=args.batch_size,
        )
        return

    run_scoring_loop(
        pipe, opt_wm, watermarking_mask, null_emb, attacks,
        gen_seed=gen_seed, start=args.start, end=args.end,
        clean_dir=clean_dir, wm_dir=wm_dir, out_dir=out_dir,
        steps=args.steps, num_inference_steps=args.num_inference_steps,
        checkpoint_every=args.checkpoint_every,
    )


if __name__ == "__main__":
    main()
