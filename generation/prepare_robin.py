"""We reconstruct the ROBIN inference code from a pinned upstream checkout."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = "6b2c2ddf5e50d7d75c71a41c84a7781d2826be1f"
BASE = {
    "inverse_stable_diffusion.py": "cbbe57788eadfcfcba914a73f50f5016ef0b3d3c5c2b257769c25ff650de1cad",
    "optim_utils.py": "5c480efb3a9934d3fb1e2e570dd39dbd936e91aedf9c5d21876d42acecbd51d4",
    "stable_diffusion_robin.py": "3ac95c1e47a47a163e921160cfd0be9ede51bcdb79fbc1077eb669629336a07d",
}


def adapt(name, raw):
    """We apply only inference changes and leave the upstream optimizer out of the study."""
    data = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != BASE[name]:
        raise ValueError(f"Unexpected upstream file {name}. We use commit {PIN}.")
    lines = data.decode("utf-8").splitlines(keepends=True)
    if name == "optim_utils.py":
        # We transform the latent in single precision and restore its original dtype.
        lines[307] = ("    orig_dtype = init_latents_w.dtype\n"
                      "    init_latents_w_f32 = init_latents_w.to(torch.float32)\n"
                      + lines[307].replace("fft2(init_latents_w)", "fft2(init_latents_w_f32)"))
        lines[308] = lines[308].replace("init_latents_w_fft.dtype", "torch.complex64")
        lines[310] = lines[310].split("#", 1)[0].rstrip() + "\n"
        lines[317] = lines[317].replace(".real", ".real.to(orig_dtype)")
    else:
        # We supply the optional image encoder and pass both arguments by name.
        if name == "inverse_stable_diffusion.py":
            lines[5] = lines[5].replace("CLIPFeatureExtractor", "CLIPImageProcessor as CLIPFeatureExtractor")
            arg, call = 43, 52
        else:
            arg, call = 59, 68
        lines[arg] = "        image_encoder=None,\n" + lines[arg]
        lines[call] = ("                image_encoder=image_encoder,\n"
                       "                requires_safety_checker=requires_safety_checker)\n")
    source = "".join(lines).encode("utf-8")
    compile(source, name, "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(args.upstream.resolve()) or out.is_relative_to(HERE.parent):
        parser.error("Output directory inside repository or source checkout")
    expected = json.loads((HERE / "environment/inference.json").read_bytes())["sources"]
    files = {k: adapt(k, (args.upstream / k).read_bytes()) for k in BASE}
    if {k: hashlib.sha256(b).hexdigest() for k, b in files.items()} != expected:
        raise ValueError("Inference source hash mismatch")
    out.mkdir(exist_ok=False)
    (out / "ckpts").mkdir()
    for name, content in files.items():
        with (out / name).open("xb") as stream:
            stream.write(content)
    print("PASS | ROBIN inference sources only |", out)
    print("We verify the separate checkpoint during generation preflight.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, SyntaxError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
