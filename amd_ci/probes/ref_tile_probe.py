#!/usr/bin/env python3
"""Probe: does the VAE tile of an edit change how well the reference photo is kept? Published Vulkan engine, no torch.

Arms per picture: whole (no tiles, the reference), load (1024 px square tile), strips (what Studio sends now).
Observes only; the pictures go into the artifact and are compared elsewhere."""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdcpp_vk_matrix_probe import REPO, HF, fetch, run_one, say, sha256, wjson
import sdcpp_vk_matrix_probe as base

FILES = {
    "dit": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"),
    "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"),
    "vae": ("black-forest-labs/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"),
}
PHOTOS = {
    "fox": "a photo of a red fox sitting in fresh snow, golden hour, detailed fur, pine trees behind",
    "shop": "a photo of a small flower shop front with a wooden sign that says OPEN DAILY, brick wall, many flower pots",
}
EDIT = "make it night, warm lamp light, light rain, keep everything else as it is"
SIZES = {"1536x1536": "1536x560:0.12857", "1536x640": "800x640:0.08"}
CELLS = [("fox", 42), ("shop", 42), ("fox", 7)]


def tile_flags(spec):
    if spec is None:
        return []
    size, _, overlap = spec.partition(":")
    return ["--vae-tiling", "--vae-tile-size", size] + (["--vae-tile-overlap", overlap] if overlap else [])


def work(shared: Path, tag: str) -> dict:
    shared.mkdir(parents=True, exist_ok=True)
    done = shared / "ref_tile.json"
    if done.is_file():
        return json.loads(done.read_text())
    out = {"tag": tag, "runs": {}}
    asset = f"sd-{tag}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
    url = f"https://github.com/{REPO}/releases/download/{tag}"
    fetch(f"{url}/{asset}", shared / asset)
    fetch(f"{url}/sd-prebuilt-sha256.json", shared / "sums.json")
    out["sha_ok"] = json.loads((shared / "sums.json").read_text()).get(asset) == sha256(shared / asset)
    with zipfile.ZipFile(shared / asset) as z:
        z.extractall(shared / "bundle")
    binary = sorted((shared / "bundle").rglob("sd-cli"))[0]
    binary.chmod(0o755)
    p = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, errors="replace")
    out["gpu_listed"] = "Vulkan0" in p.stdout + p.stderr
    models, out["fetch"] = {}, {}
    for key, (repo, name) in FILES.items():
        dest = shared / "models" / key / name
        out["fetch"][key] = fetch(f"{HF}/{repo}/resolve/main/{name}", dest)
        models[key] = str(dest)
    if not (out["sha_ok"] and out["gpu_listed"] and all("error" not in v for v in out["fetch"].values())):
        wjson(done, out)
        return out
    argv = ["--diffusion-model", models["dit"], "--vae", models["vae"], "--vae-format", "flux2", "--llm", models["llm"],
            "--steps", "4", "--cfg-scale", "1.0", "--diffusion-fa"]
    runs = shared / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    def render(name, prompt, seed, extra):
        base.PROMPT = prompt
        rec = run_one(binary, argv, ["--seed", str(seed), *extra], {}, runs / f"{name}.png", runs / f"{name}.log")
        out["runs"][name] = rec
        say(f"{name} rc={rec['rc']} sampling={rec['sampling_s']} decode={rec['decode_s']} total={rec['generate_s']}")
        wjson(shared / "partial.json", out)

    for photo, prompt in PHOTOS.items():
        render(f"photo_{photo}", prompt, 42, ["-W", "1024", "-H", "1024"])
    for i, (photo, seed) in enumerate(CELLS):
        for size, strips in SIZES.items():
            w, h = size.split("x")
            arms = [("whole", None), ("load", "1024x1024"), ("strips", strips)]
            if i == 0:
                arms.append(("whole2", None))
            for arm, spec in arms if i % 2 == 0 else arms[::-1]:
                render(f"{photo}_s{seed}_{size}_{arm}", EDIT, seed,
                       ["-W", w, "-H", h, "-r", str(runs / f"photo_{photo}.png"), *tile_flags(spec)])
    wjson(done, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shared", type=Path, default=Path(os.environ.get("AMD_CI_WORK", ".")) / "ref_tile_shared")
    ap.add_argument("--tag", default="master-982-0518b34-u44c0022")
    a, _ = ap.parse_known_args()
    try:
        got = work(a.shared, a.tag)
    except Exception as e:  # noqa: BLE001
        got = {"error": f"{type(e).__name__}: {e}"}
    keep = a.out.parent / "ref_tile_runs"
    if (a.shared / "runs").is_dir() and not keep.is_dir():
        shutil.copytree(a.shared / "runs", keep)
    wjson(a.out, {"state": a.state, "shared": got})
    return 0


if __name__ == "__main__":
    sys.exit(main())
