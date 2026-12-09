#!/usr/bin/env python3
"""Probe: the checkout's ROCm contiguous k/v wrapper on the real card: installed?, copies per call, output hash."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "cells": []}
    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = torch.version.hip
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        sys.path.insert(0, str(args.checkout / "studio" / "backend"))
        import core.inference.diffusion_attention as da
        from diffusers.models.attention_dispatch import AttentionBackendName, _AttentionBackendRegistry
        obs["module_file"] = da.__file__
        target = SimpleNamespace(device = "cuda", torch_device = "cuda:0")
        obs["rocm_arch_seen"] = da._rocm_gfx_arch(target)
        obs["installed"] = da.install_rocm_contiguous_kv(target)
        fn = _AttentionBackendRegistry._backends[AttentionBackendName.NATIVE]
        obs["wrapped"] = bool(getattr(fn, da.ROCM_CONTIGUOUS_KV_ATTR, False))
        copies = [0]
        orig = da._heads_major

        def counted(t):
            if not t.permute(0, 2, 1, 3).is_contiguous():
                copies[0] += 1
            return orig(t)

        da._heads_major = counted
        for heads in (24, 32, 64):
            for tokens in (256, 4096, 9216):
                g = torch.Generator(device = "cuda").manual_seed(0)
                q, k, v = (torch.randn(1, tokens, heads, 128, device = "cuda", dtype = torch.bfloat16, generator = g)
                           for _ in range(3))
                copies[0] = 0
                y = fn(q, k, v)
                torch.cuda.synchronize()
                obs["cells"].append({"heads": heads, "tokens": tokens, "copies": copies[0],
                                     "sha": hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16]})
                del q, k, v, y
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
