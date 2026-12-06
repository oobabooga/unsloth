#!/usr/bin/env python3
"""Probe: optimizer kernels on gradients that leave exp_avg_sq subnormal (4-bit AdamW, bf16 SR one-pass AdamW),
plus the subnormal-safe sqrt helpers against a float64 sqrt. Observes only; writes JSON via --out."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_CHILD = r'''
import importlib.util, json, sys, traceback
out = {}
try:
    import torch, triton
    import triton.language as tl
    out["torch"] = torch.__version__
    out["torch_hip"] = getattr(torch.version, "hip", None)
    out["triton"] = triton.__version__
    out["gpu"] = torch.cuda.is_available()
    if out["gpu"]:
        out["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    import unsloth.optimizers.adamw_4bit as A
    out["adamw_4bit_file"] = A.__file__
    torch.manual_seed(0)
    ws = [(torch.randn(n, device="cuda") * 0.02).to(torch.bfloat16) for n in (8192, 64)]
    ps = [torch.nn.Parameter(w.clone()) for w in ws]
    opt = A.AdamW4bit(ps, lr=0.0, weight_decay=0.0)
    for _ in range(2):
        for p in ps:
            p.grad = (torch.randn_like(p, dtype=torch.float32) * 1e-19).to(torch.bfloat16)
        opt.step()
    torch.cuda.synchronize()
    out["a4_kernel_calls"] = int(opt.kernel_calls)
    out["a4_nonfinite"] = [int((~p.detach().float().isfinite()).sum()) for p in ps]
    out["a4_changed"] = [int((p.detach() != w).sum()) for p, w in zip(ps, ws)]

    path = sys.argv[1] + "/unsloth/optimizers/bf16_stochastic_rounding.py"
    spec = importlib.util.spec_from_file_location("_sr_probe", path)
    sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
    out["sr_triton_ok"] = bool(sr._triton_ok(torch.device("cuda")))
    grads = torch.tensor([0.0, 1e-30, 1e-22, 1e-20, 1e-19, 1e-18, 1e-15, 1.0])
    grads = torch.cat([grads, -grads])
    n = grads.numel()
    p = torch.full((n,), 0.0123, dtype=torch.bfloat16, device="cuda")
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    sr._adamw_kernel[sr._grid(n)](p, grads.float().cuda(), m, v, n, 1 << 40, 0, 1.0, 0.1, 0.999, 0.001, -0.0,
        0.001 ** 0.5, 1e-8, BLOCK=sr._BLOCK, enable_fp_fusion=False)
    torch.cuda.synchronize()
    out["sr_adamw_changed"] = int((p.float() != torch.tensor(0.0123).bfloat16().float()).sum())

    @triton.jit
    def k(X, Y, Z, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = i < N
        x = tl.load(X + i, ok, 1.0)
        tl.store(Y + i, sr._sqrt_rn(x), ok)
        tl.store(Z + i, sr._sqrt(x), ok)
    g = torch.Generator().manual_seed(0)
    bits = torch.cat([torch.randint(1, 1 << 23, (100000,), generator=g), torch.randint(1 << 23, 0x7F800000, (100000,), generator=g)])
    x = bits.to(torch.int32).view(torch.float32).cuda()
    y, z = torch.empty_like(x), torch.empty_like(x)
    k[(triton.cdiv(x.numel(), 1024),)](x, y, z, x.numel(), BLOCK=1024)
    ref = torch.sqrt(x.double()).float()
    sub = x < 1.1754943508222875e-38
    out["sqrt_rn_mismatch"] = int((y.view(torch.int32) != ref.view(torch.int32)).sum())
    out["sqrt_rn_mismatch_subnormal"] = int((y.view(torch.int32) != ref.view(torch.int32))[sub].sum())
    out["sqrt_nonfinite"] = int((~z.isfinite()).sum())
    out["sqrt_max_rel_err_normal"] = float(((z.double() - ref.double()).abs() / ref.double())[~sub].max())
except Exception:
    out["error"] = traceback.format_exc()[-3000:]
print("PROBE_JSON " + json.dumps(out))
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    env = dict(os.environ, UNSLOTH_IS_PRESENT="1")
    env["PYTHONPATH"] = os.pathsep.join(x for x in (args.checkout, env.get("PYTHONPATH", "")) if x)
    try:
        r = subprocess.run([args.python, "-c", _CHILD, args.checkout], env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=1800)
        line = next((l for l in r.stdout.splitlines() if l.startswith("PROBE_JSON ")), None)
        obs.update(json.loads(line[len("PROBE_JSON "):]) if line else {"error": "no PROBE_JSON line"})
        obs["rc"] = r.returncode
        obs["stderr_tail"] = r.stderr[-2000:]
    except Exception as exc:
        obs["error"] = repr(exc)
    args.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
