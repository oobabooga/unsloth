#!/usr/bin/env python3
"""One Studio render arm per process: DiffusionBackend from --backend (base or head tree), Studio's default load of the
public FLUX.3 klein repo, 1 warm-up + N timed 1024^2 renders (fixed seeds). Records s/img, the VAE decode ms inside each
render (CUDA events around vae.decode), the ROCm fused-VAE engagement counters, peak memory and each image.
  python render.py --backend <tree>/studio/backend --out o.json --tag base_r0 [--gens 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics as st
import sys
import time
import traceback
from pathlib import Path

MODEL = "unsloth/flux-3-image-klein"
PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--gens", type = int, default = 3)
    ap.add_argument("--size", type = int, default = 1024)
    ap.add_argument("--steps", type = int, default = 16)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"tag": a.tag, "pid": os.getpid(), "model": MODEL, "steps": a.steps, "size": a.size}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        sys.path.insert(0, a.backend)
        import torch
        from core.inference.diffusion import DiffusionBackend
        from core.inference import diffusion_vae_fused as VF

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                    "studio_file": VF.__file__})
        eng = DiffusionBackend()
        t = time.time()
        eng.begin_load(MODEL, local_files_only = False)
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() - t > 3000:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.25)
        obs["load_s"] = round(time.time() - t, 2)
        st_ = eng.status() or {}
        obs["status"] = {k: v for k, v in st_.items() if isinstance(v, (str, int, float, bool)) or v is None}
        vae = eng._state.pipe.vae
        obs["vae_class"] = type(vae).__name__
        obs["vae_fused_rocm"] = getattr(vae, "_unsloth_vae_fused_rocm", 0)
        dec_ms: list = []
        inner = vae.decode

        def timed_decode(*args, **kwargs):
            e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            e0.record()
            r = inner(*args, **kwargs)
            e1.record()
            dec_ms.append((e0, e1))
            return r

        vae.decode = timed_decode
        gens = []
        for g in range(a.gens + 1):
            before = dict(VF.ENGAGED)
            n_dec = len(dec_ms)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            r = eng.generate(prompt = PROMPT, width = a.size, height = a.size, steps = a.steps, guidance = 1.0,
                             seed = 1000 + g)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            img = r["images"][0].convert("RGB")
            png = out.with_name(f"img_{a.tag}_g{g}.png")
            img.save(png)
            gens.append({
                "gen": g, "warm": g == 0, "s_per_image": round(wall, 3),
                "decode_ms": [round(e0.elapsed_time(e1), 2) for e0, e1 in dec_ms[n_dec:]],
                "engaged": {k: v - before.get(k, 0) for k, v in VF.ENGAGED.items() if v - before.get(k, 0)},
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "pix_sha": hashlib.sha256(img.tobytes()).hexdigest(), "png": png.name,
            })
            obs["gens"] = gens
            save()
        obs["vae_fused_rocm_after"] = getattr(eng._state.pipe.vae, "_unsloth_vae_fused_rocm", 0)
        obs["engaged_total"] = dict(VF.ENGAGED)
        timed = [x for x in gens if not x["warm"]]
        obs["med_s_per_image"] = st.median(x["s_per_image"] for x in timed)
        obs["med_decode_ms"] = st.median(sum(x["decode_ms"]) for x in timed)
        obs["maxrss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-6000:]
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
