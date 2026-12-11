#!/usr/bin/env python3
"""Probe: cold first fwd+bwd of fla's packed chunk_gated_delta_rule (Qwen3.5-0.8B GDN shapes) through
this checkout's unsloth fla setup, in a fresh child per arm with an empty Triton cache: seconds, kernels
compiled, configs the autotuners settled on, output / grad fingerprints. Arms: default, and
UNSLOTH_FLA_AUTOTUNE=1 (full autotune; base ignores the variable)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_CHILD = r'''
import gc, json, os, sys, time
out = {}
try:
    import torch
    out["torch"] = torch.__version__; out["hip"] = torch.version.hip
    out["arch"] = str(torch.cuda.get_device_properties(0).gcnArchName)
    import unsloth
    out["unsloth_file"] = unsloth.__file__
    import unsloth.models._utils as U
    out["has_rocm_narrow"] = hasattr(U, "patch_fla_rocm_autotune")
    U.patch_fla_autotuner_fast_path()
    import fla
    out["fla_file"] = fla.__file__
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.utils.cache import CachedAutotuner
    out["narrow_installed"] = bool(getattr(CachedAutotuner.prune_configs, "_unsloth_rocm_narrow", False))
    H, D, T = 16, 128, 1024
    dev, dt = "cuda", torch.bfloat16
    gen = torch.Generator(device=dev).manual_seed(0)
    r = lambda *s: torch.randn(*s, device=dev, dtype=dt, generator=gen)
    q, k, v = r(1, T, H, D), r(1, T, H, D), r(1, T, H, D)
    g = (-torch.rand(1, T, H, device=dev, generator=gen) * 0.1)
    beta = r(1, T, H).sigmoid()
    do = r(1, T, H, D)
    cu = torch.tensor([0, 17, 300, 700, T], device=dev, dtype=torch.int32)
    ins = [t.detach().clone().requires_grad_() for t in (q, k, v, g, beta)]
    def step():
        o, _ = chunk_gated_delta_rule(*ins, use_qk_l2norm_in_kernel=True, cu_seqlens=cu)
        grads = torch.autograd.grad(o, ins, do)
        torch.cuda.synchronize()
        return o, grads
    t0 = time.perf_counter(); o, grads = step(); out["first_s"] = round(time.perf_counter() - t0, 2)
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); o2, g2 = step(); ts.append(time.perf_counter() - t0)
    ts.sort(); out["steady_ms"] = round(1000 * ts[len(ts) // 2], 3)
    out["deterministic_repeat"] = bool(torch.equal(o, o2) and all(torch.equal(a, b) for a, b in zip(grads, g2)))
    fp = {}
    for name, t in zip(["o", "dq", "dk", "dv", "dg", "dbeta"], [o, *grads]):
        t64 = t.double()
        fp[name] = {"sum": float(t64.sum()), "norm": float(t64.norm()), "finite": bool(torch.isfinite(t).all())}
    out["fingerprint"] = fp
    # Save raw tensors so criteria can compare arms bit-for-bit.
    torch.save({n: t.detach().cpu() for n, t in zip(["o", "dq", "dk", "dv", "dg", "dbeta"], [o, *grads])}, os.environ["PROBE_TENSORS"])
    picks, ncand = {}, {}
    for obj in gc.get_objects():
        if isinstance(obj, CachedAutotuner) and getattr(obj, "cache", None):
            picks[obj.kernel_name] = sorted({f"{c.kwargs} w{c.num_warps} s{c.num_stages}" for c in obj.cache.values()})
            ncand[obj.kernel_name] = len(obj.configs)
    out["picks"] = picks; out["n_candidates"] = ncand
except Exception as e:
    import traceback
    out["error"] = repr(e); out["tb"] = traceback.format_exc()[-3000:]
cache = os.environ["TRITON_CACHE_DIR"]
n = 0
for root, dirs, files in os.walk(cache):
    n += sum(f.endswith((".hsaco", ".cubin")) for f in files)
out["compiled_binaries"] = n
print("PROBE_JSON " + json.dumps(out), flush=True)
'''


def run_arm(checkout: Path, arm: str, tensors: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(checkout) + os.pathsep + env.get("PYTHONPATH", "")
    env["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="tc_", dir=os.environ.get("RUNNER_TEMP"))
    env["UNSLOTH_COMPILE_LOCATION"] = tempfile.mkdtemp(prefix="uc_", dir=os.environ.get("RUNNER_TEMP"))
    env["PROBE_TENSORS"] = str(tensors)
    env.pop("UNSLOTH_FLA_AUTOTUNE", None)
    if arm == "full_autotune":
        env["UNSLOTH_FLA_AUTOTUNE"] = "1"
    p = subprocess.run([sys.executable, "-c", _CHILD], env=env, capture_output=True, text=True,
                       timeout=3600, cwd=tempfile.mkdtemp(dir=os.environ.get("RUNNER_TEMP")))
    line = [l for l in p.stdout.splitlines() if l.startswith("PROBE_JSON ")]
    res = json.loads(line[-1][len("PROBE_JSON "):]) if line else {"error": f"rc={p.returncode}",
                                                                 "stderr": p.stderr[-3000:]}
    res["rc"] = p.returncode
    res["tensors"] = str(tensors)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subdir", default="studio/backend")
    args = ap.parse_args()
    obs = {"state": args.state, "arms": {}}
    tdir = args.out.parent
    for arm in ("default", "full_autotune"):
        obs["arms"][arm] = run_arm(args.checkout.resolve(), arm, tdir / f"tensors_{args.state}_{arm}.pt")
    args.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
