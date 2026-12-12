#!/usr/bin/env python3
"""Probe (codex r8 round 2): observe only, writes JSON to --out.

  --part ltx   Windows ROCm: LTX-2.x video VAE (Studio's _VIDEO_VAE_CONFIG, seeded random weights, no download),
               Studio's noclone + per-tap installs from this state's checkout, untiled decode of a seeded latent.
               A smoke size first (harness check), then the target size in 3 fresh processes. Per process: first and
               warm decode seconds, peak allocated / reserved bytes, output sha256, per-tap and LTX-edge call counts.
  --part qwen  SDPA kernels and sdpa_math_only on this device (decides whether the bounded Qwen-Image-2.1 math
               processor is installed at all), plus the cost of the single-tensor torch.cat the r8-002-5 patch skips
               at the 1024^2 attention size.

  python r8r2_probe.py --state head --checkout states/head --out obs_head.json --part ltx,qwen
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")

LTX_CHILD = r'''
import hashlib, json, sys, time, types
backend, lat, dtype_name, out_path = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, backend)
import torch
from diffusers import AutoencoderKLLTX2Video
from core.inference import video_vae_rocm_pertap as P
from core.inference.video_ltx2 import _VIDEO_VAE_CONFIG
res = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "pertap_file": P.__file__,
       "has_edges": hasattr(P, "ltx_edge_calls")}
import diffusers
res["diffusers"] = diffusers.__version__
dtype = getattr(torch, dtype_name)
cfg = {k: v for k, v in dict(_VIDEO_VAE_CONFIG).items() if not k.startswith("_")}
torch.manual_seed(0)
vae = AutoencoderKLLTX2Video(**cfg).eval()
vae = vae.to("cuda", dtype)
vae.use_tiling = False
try:
    from core.inference.diffusion_vae_noclone import install_on_pipe as nc
    res["noclone"] = nc(types.SimpleNamespace(vae = vae))
except Exception as exc:
    res["noclone_error"] = repr(exc)[:300]
res["pertap_installed"] = P.install(vae)
g = torch.Generator().manual_seed(1)
z = torch.randn(*lat, generator = g).to("cuda", dtype)
runs = []
with torch.inference_mode():
    for i in range(2):
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        c0, e0 = P.pertap_calls(vae), (P.ltx_edge_calls(vae) if res["has_edges"] else 0)
        t0 = time.perf_counter()
        y = vae.decode(z, return_dict = False)[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        h = hashlib.sha256(y.contiguous().view(torch.int16 if y.element_size() == 2 else torch.int32).cpu().numpy().tobytes()).hexdigest()
        runs.append({"s": round(dt, 3), "peak_alloc": torch.cuda.max_memory_allocated(),
                     "peak_reserved": torch.cuda.max_memory_reserved(), "base_alloc": base_alloc,
                     "pertap": P.pertap_calls(vae) - c0,
                     "edges": (P.ltx_edge_calls(vae) if res["has_edges"] else 0) - e0,
                     "sha": h, "shape": list(y.shape), "finite": bool(torch.isfinite(y).all())})
        del y
res["runs"] = runs
open(out_path, "w", encoding = "utf-8").write(json.dumps(res))
'''

QWEN_CHILD = r'''
import json, sys, types
backend, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, backend)
import torch
res = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None)}
from core.inference import diffusion_attention as A
tgt = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0)
res["kernels"] = list(A.available_sdpa_kernels(tgt))
res["math_only"] = bool(A.sdpa_math_only(tgt))
# Qwen-Image-2.1 1024^2: 4096 image tokens + a short prompt, 32 heads x 128, bf16.
x = torch.randn(1, 4096 + 256, 32, 128, device = "cuda", dtype = torch.bfloat16)
for _ in range(5):
    torch.cat([x], dim = 1)
torch.cuda.synchronize()
times = []
for _ in range(7):
    s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    s.record()
    for _ in range(20):
        y = torch.cat([x], dim = 1)
    e.record(); torch.cuda.synchronize()
    times.append(s.elapsed_time(e) / 20)
times.sort()
res["cat_ms_median"] = times[len(times) // 2]
res["cat_ms_all"] = [round(t, 4) for t in times]
res["cat_bytes"] = x.numel() * x.element_size()
open(out_path, "w", encoding = "utf-8").write(json.dumps(res))
'''


def child(code: str, args: list, work: Path, tag: str, timeout: int = 2400) -> dict:
    out = work / f"{tag}.json"
    script = work / f"{tag}_child.py"
    script.write_text(code, encoding = "utf-8")
    env = dict(os.environ)
    for k in TOKEN_VARS:
        env.pop(k, None)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", str(script), *args, str(out)], capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", env = env, timeout = timeout)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-2500:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    rec = {"tag": tag, "rc": rc, "wall": round(time.time() - t0, 1)}
    try:
        rec.update(json.loads(out.read_text(encoding = "utf-8")))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"no result: {exc}"[:300]
        rec["tail"] = tail
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--part", default = "ltx,qwen")
    ap.add_argument("--reps", type = int, default = 3)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    work = out.parent / f"r8r2_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "platform": sys.platform, "parts": a.part}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    try:
        import torch
        obs["torch"], obs["hip"] = torch.__version__, getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if obs["gpu"] else None
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    save()
    parts = a.part.split(",")
    if "qwen" in parts:
        obs["qwen"] = child(QWEN_CHILD, [backend], work, "qwen", 900)
        save()
    if "ltx" in parts:
        # smoke: 512x288x25, nothing crosses 2 GiB; target: 1920x1088x121 (latent 16x34x60), top level 4.0 GB input.
        obs["ltx_smoke"] = child(LTX_CHILD, [backend, json.dumps([1, 128, 4, 9, 16]), "bfloat16"], work, "smoke", 900)
        save()
        if obs["ltx_smoke"].get("rc") == 0:
            # untimed: fills the MIOpen find cache so the first timed process of either state starts warm
            obs["ltx_warm"] = child(LTX_CHILD, [backend, json.dumps([1, 128, 16, 34, 60]), "bfloat16"], work, "warm")
            save()
            reps = []
            for i in range(a.reps):
                reps.append(child(LTX_CHILD, [backend, json.dumps([1, 128, 16, 34, 60]), "bfloat16"], work, f"big{i}"))
                obs["ltx"] = reps
                save()
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
