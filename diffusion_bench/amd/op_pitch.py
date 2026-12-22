#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Row stride of weights and activations in LTX-2.5 sized bf16 products (K, K + 64), copy included, and whether a compiled
FFN keeps a strided input of its second product. Prints one JSON line per case."""

import json
import statistics
import time

import torch
import torch.nn.functional as F

P, DEV, DT = 64, "cuda", torch.bfloat16
torch.manual_seed(0)


def strided(t):
    buf = torch.empty((*t.shape[:-1], t.shape[-1] + P), dtype = t.dtype, device = t.device)
    out = buf[..., : t.shape[-1]]
    out.copy_(t)
    return out


def race(arms, rounds = 12, warm = 3):
    times = {k: [] for k in arms}
    for i in range(rounds + warm):
        for k in list(arms) if i % 2 else list(arms)[::-1]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            arms[k]()
            torch.cuda.synchronize()
            if i >= warm:
                times[k].append((time.perf_counter() - t0) * 1e3)
    return {k: round(statistics.median(v), 3) for k, v in times.items()}


def emit(**kw):
    print("OP " + json.dumps(kw), flush = True)


@torch.inference_mode()
def main():
    print(torch.__version__, torch.cuda.get_device_name(0), flush = True)
    for M in (3520, 14080):
        for name, N, K in (("square", 4096, 4096), ("ffn_up", 16384, 4096), ("ffn_down", 4096, 16384)):
            w = torch.randn(N, K, device = DEV, dtype = DT) * 0.02
            x = torch.randn(1, M, K, device = DEV, dtype = DT)
            wp, xp = strided(w), strided(x)
            arms = {
                "contiguous": lambda: F.linear(x, w),
                "weight": lambda: F.linear(x, wp),
                "weight_act": lambda: F.linear(xp, wp),
                "weight_act_with_copy": lambda: F.linear(strided(x), wp),
            }
            ref = arms["contiguous"]()
            same = {k: bool(torch.equal(f(), ref)) for k, f in arms.items()}
            emit(case = name, tokens = M, ms = race(arms), equal = same)
            del w, x, wp, xp, ref
            torch.cuda.empty_cache()

        up = strided(torch.randn(16384, 4096, device = DEV, dtype = DT) * 0.02)
        down = strided(torch.randn(4096, 16384, device = DEV, dtype = DT) * 0.02)
        x = torch.randn(1, M, 4096, device = DEV, dtype = DT)

        def plain(y):
            return F.linear(F.gelu(F.linear(y, up), approximate = "tanh"), down)

        def in_buffer(y):
            h = F.gelu(F.linear(y, up), approximate = "tanh")
            buf = h.new_empty((*h.shape[:-1], h.shape[-1] + P))
            buf[..., : h.shape[-1]] = h
            return F.linear(buf[..., : h.shape[-1]], down)

        c_plain, c_buf = torch.compile(plain), torch.compile(in_buffer)
        arms = {
            "eager": lambda: plain(x),
            "eager_strided": lambda: in_buffer(x),
            "compiled": lambda: c_plain(x),
            "compiled_strided": lambda: c_buf(x),
        }
        ref = arms["compiled"]()
        same = {k: bool(torch.equal(f(), ref)) for k, f in arms.items()}
        emit(case = "ffn", tokens = M, ms = race(arms), equal = same)


if __name__ == "__main__":
    main()
