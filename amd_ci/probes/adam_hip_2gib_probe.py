#!/usr/bin/env python3
"""Probe: a small weight steps first, then a 2 GiB+ tensor on the same Adam kernel route (per weight launch).
The gradient is uniform, so every element of the large weight and moments must end up equal. Records how many
elements differ from element 0 and how many cached launchers exist afterwards."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def _uniform(t):
    return int((t != t.reshape(-1)[0]).sum().item())


def _case32(ab, torch):
    dev = "cuda"
    small = torch.full((8192,), 0.5, dtype = torch.bfloat16, device = dev)
    gs = torch.ones_like(small)
    s1s, s2s = torch.zeros(8192, device = dev), torch.zeros(8192, device = dev)
    ab.adam_32bit_step(small, gs, s1s, s2s, 1, 1e-3, 0.9, 0.999, 1e-8, 0.0)
    n = 151936 * 4096
    p = torch.full((n,), 0.5, dtype = torch.bfloat16, device = dev)
    g = torch.ones_like(p)
    s1, s2 = torch.zeros(n, device = dev), torch.zeros(n, device = dev)
    ab.adam_32bit_step(p, g, s1, s2, 1, 1e-3, 0.9, 0.999, 1e-8, 0.0)
    torch.cuda.synchronize()
    out = {"n": n, "moment_bytes": s1.untyped_storage().size(), "s1_differ": _uniform(s1),
           "s2_differ": _uniform(s2), "p_differ": _uniform(p), "s1_0": float(s1[0]), "s1_last": float(s1[-1]),
           "p_0": float(p[0]), "p_last": float(p[-1]), "small_p0": float(small[0])}
    del p, g, s1, s2
    torch.cuda.empty_cache()
    return out


def _case8(ab, torch):
    import bitsandbytes.functional as F
    dev = "cuda"
    q1 = F.create_dynamic_map(signed = True).to(dev)
    q2 = F.create_dynamic_map(signed = False).to(dev)
    z1 = int(torch.argmin(q1.abs()))
    z2 = int(torch.argmin(q2.abs()))

    def state(n):
        blocks = -(n // -ab.BLOCKSIZE)
        return (torch.full((n,), z1, dtype = torch.uint8, device = dev),
                torch.full((n,), z2, dtype = torch.uint8, device = dev),
                torch.zeros(blocks, device = dev), torch.zeros(blocks, device = dev))

    small = torch.full((8192,), 0.5, dtype = torch.bfloat16, device = dev)
    a, b, c, d = state(8192)
    ab.adam_8bit_blockwise_step(small, torch.ones_like(small), a, b, q1, q2, c, d, 1, 1e-2, 0.9, 0.999, 1e-8, 0.0)
    n = 151936 * 8192
    p = torch.full((n,), 0.5, dtype = torch.bfloat16, device = dev)
    g = torch.ones_like(p)
    a, b, c, d = state(n)
    ab.adam_8bit_blockwise_step(p, g, a, b, q1, q2, c, d, 1, 1e-2, 0.9, 0.999, 1e-8, 0.0)
    torch.cuda.synchronize()
    out = {"n": n, "weight_bytes": p.untyped_storage().size(), "p_differ": _uniform(p),
           "p_unchanged": int((p == 0.5).sum().item()), "p_0": float(p[0]), "p_last": float(p[-1])}
    del p, g, a, b, c, d
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    sys.path.insert(0, args.checkout)
    obs = {"state": args.state}
    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.is_available()
        if obs["gpu"]:
            obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        import triton
        obs["triton"] = triton.__version__
        from unsloth.kernels import adam8bit_blockwise as ab
        obs["module"] = ab.__file__
        obs["has_hip_key"] = hasattr(ab, "_HIP")
        for name, fn in (("adam32", _case32), ("adam8", _case8)):
            before = len(ab._LAUNCHERS)
            try:
                r = fn(ab, torch)
                r["launchers_added"] = len(ab._LAUNCHERS) - before
                obs[name] = r
            except Exception as e:
                obs[name] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
    except Exception as e:
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["tb"] = traceback.format_exc()[-2000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
