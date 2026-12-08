#!/usr/bin/env python3
"""Probe: block FP8 LoRA-style forward + backward on the real GPU, per new row count: which route ran (fp8 GEMM or
dequant + 16-bit matmul), seconds per call, error vs the dequantized reference. Then the checkout's route test file."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_CHILD = r'''
import json, sys, time
out = sys.argv[1]
res = {"calls": [], "done": False}
def dump():
    open(out, "w", encoding="utf-8").write(json.dumps(res))
import torch
import triton
res["torch"] = torch.__version__; res["hip"] = torch.version.hip; res["triton"] = triton.__version__
res["arch"] = torch.cuda.get_device_properties(0).gcnArchName if torch.version.hip else torch.cuda.get_device_name(0)
from unsloth.kernels import fp8
import unsloth
res["unsloth_file"] = unsloth.__file__
res["block_matmul"] = getattr(fp8.fp8_block_matmul, "__name__", str(fp8.fp8_block_matmul))
counts = {"gemm": 0, "dequant": 0}
real_gemm, real_deq = fp8.fp8_block_matmul, fp8._blockwise_weight_dequant_any_shape
def gemm(*a, **k):
    counts["gemm"] += 1
    return real_gemm(*a, **k)
def deq(*a, **k):
    counts["dequant"] += 1
    return real_deq(*a, **k)
fp8.fp8_block_matmul = gemm
fp8._blockwise_weight_dequant_any_shape = deq
torch.manual_seed(0)
N = K = 1024
w = (torch.randn(N, K, device="cuda") * 0.4).to(torch.float8_e4m3fn)
s = torch.rand(N // 128, K // 128, device="cuda", dtype=torch.float32) + 0.5
w_ref = (w.float().reshape(N // 128, 128, K // 128, 128) * s[:, None, :, None]).reshape(N, K)
dump()
for M in (200, 333, 517, 1000):
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    before = dict(counts)
    torch.cuda.synchronize(); t = time.perf_counter()
    y = fp8.fp8_torch_block_quant_forward(x, w, s)
    y.float().sum().backward()
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    ref = x.detach().float() @ w_ref.t()
    err = ((y.float() - ref).norm() / ref.norm()).item()
    gref = torch.ones(M, N, device="cuda") @ w_ref
    gerr = ((x.grad.float() - gref).norm() / gref.norm()).item()
    res["calls"].append({"M": M, "seconds": dt, "rel_err": err, "grad_rel_err": gerr,
                         "gemm": counts["gemm"] - before["gemm"], "dequant": counts["dequant"] - before["dequant"]})
    dump()
res["done"] = True
dump()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--timeout", type = int, default = 900)
    a = ap.parse_args()
    obs = {"state": a.state}
    tmp = a.out.with_suffix(".child.json")
    script = a.out.with_suffix(".child.py")
    script.write_text(_CHILD, encoding = "utf-8")
    t = time.time()
    try:
        p = subprocess.run([sys.executable, str(script), str(tmp)], cwd = str(a.checkout), timeout = a.timeout,
                           capture_output = True, text = True)
        obs["route_rc"] = p.returncode
        obs["route_tail"] = (p.stdout + p.stderr)[-3000:]
        obs["route_timed_out"] = False
    except subprocess.TimeoutExpired as e:
        obs["route_timed_out"] = True
        obs["route_tail"] = str((e.stdout or b"")[-1500:]) + str((e.stderr or b"")[-1500:])
    obs["route_wall_s"] = time.time() - t
    try:
        obs["route"] = json.loads(tmp.read_text(encoding = "utf-8"))
    except Exception as e:
        obs["route"] = {"error": repr(e)}
    test = a.checkout / "tests" / "test_fp8_rocm_no_mma_gemm_route.py"
    if test.exists():
        try:
            p = subprocess.run([sys.executable, "-m", "pytest", str(test), "-q", "-rs", "-o", "addopts=",
                                "-p", "no:cacheprovider"], cwd = str(a.checkout), timeout = 900,
                               capture_output = True, text = True)
            obs["pytest_rc"] = p.returncode
            obs["pytest_tail"] = (p.stdout + p.stderr)[-3000:]
        except subprocess.TimeoutExpired:
            obs["pytest_rc"] = "timeout"
    else:
        obs["pytest_rc"] = None
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


if __name__ == "__main__":
    main()
