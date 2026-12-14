#!/usr/bin/env python3
"""Probe: MiniMax-H3-Image vision patch embed on a cold MIOpen cache, placed through this checkout's
_place_text_encoder. Each run is a fresh child with its own empty MIOpen user db and kernel cache; it times the
first and second call of the Qwen3-VL patch embed Conv3d at N patches and compares the output to an fp32 matmul."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_CHILD = r'''
import json, sys, time, types
backend, out_path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, backend)
res = {}
try:
    import torch
    res["torch"] = torch.__version__
    res["hip"] = getattr(torch.version, "hip", None)
    res["gpu_available"] = torch.cuda.is_available()
    res["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if res["gpu_available"] else None
    from core.inference import diffusion_minimax_h3_image as h3i

    class Qwen3VLVisionPatchEmbed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv3d(3, 1152, kernel_size = (2, 16, 16), stride = (2, 16, 16), bias = True)

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Module()
            self.visual.patch_embed = Qwen3VLVisionPatchEmbed()

    torch.manual_seed(0)
    enc = Enc().to(torch.bfloat16)
    plan = types.SimpleNamespace(placement = h3i.PLACE_RESIDENT)
    h3i._place_text_encoder(types.SimpleNamespace(), enc, plan, "cuda")
    proj = enc.visual.patch_embed.proj
    res["patched"] = bool(getattr(proj, "_unsloth_patch_embed_linear", False))
    res["proj_device"] = str(proj.weight.device)
    x = torch.randn(n, 3, 2, 16, 16, device = "cuda", dtype = torch.bfloat16)
    torch.cuda.synchronize()
    t = time.perf_counter(); y = proj(x); torch.cuda.synchronize(); res["first_call_s"] = time.perf_counter() - t
    t = time.perf_counter(); y = proj(x); torch.cuda.synchronize(); res["second_call_s"] = time.perf_counter() - t
    ref = torch.nn.functional.linear(x.float().flatten(1), proj.weight.float().flatten(1), proj.bias.float())
    yy = y.float().flatten(1)
    res["out_shape"] = list(y.shape)
    res["finite"] = bool(torch.isfinite(yy).all())
    res["rel_err_vs_fp32"] = float((yy - ref).norm() / ref.norm())
except Exception as e:
    import traceback
    res["error"] = f"{type(e).__name__}: {e}"[:400]
    res["tb"] = traceback.format_exc()[-1500:]
open(out_path, "w").write(json.dumps(res))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    ap.add_argument("--patches", type = int, default = 16384)
    ap.add_argument("--repeats", type = int, default = 2)
    ap.add_argument("--timeout", type = int, default = 900)
    args = ap.parse_args()
    backend = args.checkout / args.subdir
    obs: dict = {"state": args.state, "patches": args.patches, "runs": []}
    for i in range(args.repeats):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ)
            for k in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"):
                env[k] = os.path.join(td, k.lower())
                os.makedirs(env[k], exist_ok = True)
            env.pop("UNSLOTH_PATCH_EMBED_LINEAR", None)
            res_path = Path(td) / "res.json"
            t0 = __import__("time").perf_counter()
            try:
                r = subprocess.run([sys.executable, "-c", _CHILD, str(backend), str(res_path), str(args.patches)],
                                   cwd = backend, env = env, capture_output = True, text = True,
                                   timeout = args.timeout)
                run = json.loads(res_path.read_text(encoding = "utf-8")) if res_path.is_file() else {}
                if r.returncode != 0 or not run:
                    run.setdefault("error", f"rc={r.returncode} stderr={r.stderr[-600:]}")
                run["rc"] = r.returncode
            except subprocess.TimeoutExpired:
                run = {"error": f"timeout after {args.timeout} s", "timed_out": True}
            run["process_s"] = __import__("time").perf_counter() - t0
            obs["runs"].append(run)
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
