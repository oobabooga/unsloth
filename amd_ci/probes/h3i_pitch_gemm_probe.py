#!/usr/bin/env python3
"""Probe (r33 I-6de20c8e, gfx1151): MiniMax-H3-Image block GEMMs with the weight stored contiguous (lda = K) vs as a
view of an [N, K + 64] buffer (diffusion_rocm_weight_pitch's default pitch), bf16 F.linear, no TunableOp. Observes
only; criteria/h3i_pitch_gemm.py judges. Shapes from MiniMaxAI/MiniMax-H3-Image transformer/config.json (hidden 5376,
ffn 14336, SwiGLU): fused to_qkv [16128, 5376], to_out [5376, 5376], ff.net.0 [28672, 5376], ff.net.2 [5376, 14336];
separate to_q/k/v [5376, 5376] too. M = 1280 (1024^2: 1024 image + text tokens) and 4352 (2048^2).
Arms interleave per repeat (contig / padded order alternates). Runs identically in every state: the base and head
runs are an A/A pair. Writes JSON to --out only.

  python h3i_pitch_gemm_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

SHAPES = {
    "to_qkv_fused": (16128, 5376),
    "to_q": (5376, 5376),
    "to_out": (5376, 5376),
    "ff_net0": (28672, 5376),
    "ff_net2": (5376, 14336),
}
MS = (1280, 4352)
PITCH = 64


def bench(torch, fn, iters):
    start = torch.cuda.Event(enable_timing = True)
    end = torch.cuda.Event(enable_timing = True)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 7)
    ap.add_argument("--iters", type = int, default = 20)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    obs: dict = {"state": a.state, "platform": sys.platform, "args": vars(a), "pitch": PITCH}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        import torch
        import torch.nn.functional as F

        props = torch.cuda.get_device_properties(0)
        obs["env"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                      "arch": getattr(props, "gcnArchName", None), "name": props.name,
                      "tunableop_enabled": bool(torch.cuda.tunable.is_enabled())}
        save()
        torch.manual_seed(0)
        res = {}
        for m in MS:
            x = torch.randn(m, 5376, device = "cuda", dtype = torch.bfloat16)
            x14 = torch.randn(m, 14336, device = "cuda", dtype = torch.bfloat16)
            for name, (n, k) in SHAPES.items():
                w = (torch.randn(n, k, device = "cuda", dtype = torch.bfloat16) * 0.02).contiguous()
                buf = torch.empty(n, k + PITCH, device = "cuda", dtype = torch.bfloat16)
                buf[:, :k].copy_(w)
                wp = buf[:, :k]
                inp = x14 if k == 14336 else x
                y0 = F.linear(inp, w)
                y1 = F.linear(inp, wp)
                torch.cuda.synchronize()
                equal = bool(torch.equal(y0, y1))
                max_abs = float((y0.float() - y1.float()).abs().max())
                del y0, y1
                c, p = [], []
                for r in range(a.reps):
                    arms = [("c", w), ("p", wp)] if r % 2 == 0 else [("p", wp), ("c", w)]
                    for tag, ww in arms:
                        ms = bench(torch, lambda: F.linear(inp, ww), a.iters)
                        (c if tag == "c" else p).append(ms)
                key = f"{name}@M{m}"
                res[key] = {"n": n, "k": k, "m": m, "equal": equal, "max_abs": max_abs,
                            "contig_ms": [round(v, 4) for v in c], "padded_ms": [round(v, 4) for v in p],
                            "contig_med": round(st.median(c), 4), "padded_med": round(st.median(p), 4)}
                obs["gemm"] = res
                save()
                del w, buf, wp
                torch.cuda.empty_cache()
        obs["done"] = True
    except Exception:  # noqa: BLE001
        import traceback
        obs["error"] = traceback.format_exc()[-3000:]
    obs["t_end"] = time.time()
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
