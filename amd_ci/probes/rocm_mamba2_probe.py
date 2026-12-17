#!/usr/bin/env python3
"""Probe: on real ROCm with hipcc hidden from PATH, what this checkout's Studio SSM provisioning does for a
Mamba-2 load that cannot run without mamba_ssm (Nemotron-H remote code) and for a native Mamba-2 hybrid
(Falcon-H1); then, if mamba_ssm became importable, run its Triton chunk scan on the GPU against a torch
sequential-scan reference. Each step runs in a fresh child; mamba_ssm / causal_conv1d are removed before
and after so states do not see each other's installs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_PROVISION = r'''
import json, os, sys, shutil
sys.path.insert(0, sys.argv[1])
out = {}
import torch
out["torch"] = torch.__version__
out["torch_hip"] = getattr(torch.version, "hip", None)
out["gpu"] = torch.cuda.is_available() and torch.cuda.device_count() > 0
out["hipcc_on_path"] = shutil.which("hipcc")
from utils import ssm_runtime as sr
msgs = []
def cb(m, *a, **k):
    msgs.append(str(m))
native = sr.SsmKernels(causal_conv1d=True, mamba_ssm=True, mamba_ssm_required=True,
    probe="tiiuae/Falcon-H1-0.5B-Instruct", model_types=frozenset({"falcon_h1"}))
fatal = sr.SsmKernels(causal_conv1d=True, mamba_ssm=True, mamba_ssm_required=True,
    probe="unsloth/NVIDIA-Nemotron-3-Nano-4B", model_types=frozenset({"nemotron_h"}),
    mamba_ssm_fatal=True, remote_code_used=True)
out["native_triton_route"] = bool(sr.mamba2_runs_on_triton(native))
try:
    import transformers
    out["transformers"] = transformers.__version__
except Exception as e:
    out["transformers"] = repr(e)
for fn in ("_transformers_resolves_kernels_per_function", "_zoo_has_mamba2_triton_drop_ins", "_mamba_ssm_floor_reason"):
    try:
        out[fn] = getattr(sr, fn)()
    except Exception as e:
        out[fn] = repr(e)
out["cc_on_path"] = shutil.which("cc") or shutil.which("gcc")
route = bool(sr.mamba2_runs_on_triton(fatal))
out["fatal_triton_route"] = route
try:
    inst = sr.ensure_ssm_runtime(fatal.probe, status_cb=cb, wants_causal_conv1d=True, is_ssm=True,
        mamba_ssm_required=True, mamba_ssm_fatal=True, mamba2_triton=route)
    out["fatal_load"] = {"ok": True, "installed": list(inst)}
except Exception as e:
    out["fatal_load"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
out["messages"] = msgs
if not out["fatal_load"].get("ok") and out["native_triton_route"]:
    msgs2 = []
    try:
        inst = sr.ensure_ssm_runtime(native.probe, status_cb=lambda m, *a, **k: msgs2.append(str(m)),
            wants_causal_conv1d=True, is_ssm=True, mamba_ssm_required=True, mamba_ssm_fatal=False,
            mamba2_triton=True)
        out["native_load"] = {"ok": True, "installed": list(inst)}
    except Exception as e:
        out["native_load"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    out["native_messages"] = msgs2
print("PROBE_JSON " + json.dumps(out))
'''

_KERNEL = r'''
import json, sys, importlib.util
out = {"mamba_ssm": importlib.util.find_spec("mamba_ssm") is not None,
       "selective_scan_cuda": importlib.util.find_spec("selective_scan_cuda") is not None}
try:
    import torch, torch.nn.functional as F
    import mamba_ssm
    out["mamba_ssm_file"] = mamba_ssm.__file__
    out["mamba_ssm_version"] = getattr(mamba_ssm, "__version__", None)
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    torch.manual_seed(0)
    b, l, h, p, g, n = 2, 200, 4, 16, 2, 16
    dev = "cuda"
    x = torch.randn(b, l, h, p, device=dev)
    dt = F.softplus(torch.randn(b, l, h, device=dev) - 2)
    A = -torch.rand(h, device=dev) - 0.5
    B = torch.randn(b, l, g, n, device=dev)
    C = torch.randn(b, l, g, n, device=dev)
    D = torch.randn(h, device=dev)
    # torch sequential reference, fp32
    rep = h // g
    Bh = B.repeat_interleave(rep, dim=2); Ch = C.repeat_interleave(rep, dim=2)
    s = torch.zeros(b, h, p, n, device=dev)
    ys = []
    for t in range(l):
        dA = torch.exp(dt[:, t] * A)[:, :, None, None]
        s = s * dA + (dt[:, t][:, :, None, None] * x[:, t][:, :, :, None] * Bh[:, t][:, :, None, :])
        ys.append(torch.einsum("bhpn,bhn->bhp", s, Ch[:, t]))
    ref = torch.stack(ys, 1) + x * D[None, None, :, None]
    res = {}
    for dtype in (torch.float32, torch.bfloat16):
        xx = x.detach().to(dtype).clone().requires_grad_(True)
        BB, CC = B.to(dtype), C.to(dtype)
        y = mamba_chunk_scan_combined(xx, dt, A, BB, CC, chunk_size=64, D=D)
        y.float().sum().backward()
        err = (y.float() - ref).abs().max().item()
        res[str(dtype)] = {"max_abs_err": err, "ref_scale": ref.abs().max().item(),
                           "finite": bool(torch.isfinite(y).all().item()),
                           "grad_finite": bool(torch.isfinite(xx.grad).all().item()),
                           "grad_norm": xx.grad.float().norm().item()}
    out["scan"] = res
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"
print("PROBE_JSON " + json.dumps(out))
'''


def _clean_env(farm_root: Path) -> dict:
    """PATH without hipcc: a directory holding hipcc (ROCm images also link it into /usr/bin) is replaced by
    a symlink farm of everything else in it, so gcc / cc stay reachable for Triton's launcher build."""
    env = dict(os.environ)
    names = {"hipcc" + e for e in ("", ".exe", ".bat", ".cmd")}
    keep = []
    for i, d in enumerate(env.get("PATH", "").split(os.pathsep)):
        if not d:
            continue
        if not any(os.path.exists(os.path.join(d, n)) for n in names):
            keep.append(d)
            continue
        farm = farm_root / f"p{i}"
        farm.mkdir(parents=True, exist_ok=True)
        try:
            entries = os.listdir(d)
        except OSError:
            entries = []
        for e in entries:
            if e in names:
                continue
            try:
                os.symlink(os.path.join(d, e), farm / e)
            except OSError:
                pass
        keep.append(str(farm))
    env["PATH"] = os.pathsep.join(keep)
    for k in ("HIPCC", "ROCM_PATH", "HIP_PATH"):
        env.pop(k, None)
    return env


def _uninstall(py: str) -> str:
    uv = shutil.which("uv")
    cmd = ([uv, "pip", "uninstall", "--python", py, "mamba_ssm", "mamba-ssm", "causal_conv1d", "causal-conv1d"]
           if uv else [py, "-m", "pip", "uninstall", "-y", "mamba_ssm", "causal_conv1d"])
    r = subprocess.run(cmd, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-400:]


def _child(code: str, args: list, env: dict, timeout: int) -> dict:
    try:
        r = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                           env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": f"timeout {timeout}s"}
    for line in r.stdout.splitlines():
        if line.startswith("PROBE_JSON "):
            return json.loads(line[len("PROBE_JSON "):])
    return {"error": f"rc={r.returncode}", "tail": (r.stdout + r.stderr)[-3000:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subdir", default="studio/backend")
    a = ap.parse_args()
    backend = str((a.checkout / a.subdir).resolve())
    import tempfile
    env = _clean_env(Path(tempfile.mkdtemp(prefix="nohipcc_")))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (backend, env.get("PYTHONPATH", "")) if p)
    obs = {"state": a.state, "hipcc_originally_on_path": shutil.which("hipcc"),
           "python": sys.executable}
    obs["uninstall_before"] = _uninstall(sys.executable)
    obs["provision"] = _child(_PROVISION, [backend], env, 1800)
    obs["kernel"] = _child(_KERNEL, [], env, 900)
    obs["uninstall_after"] = _uninstall(sys.executable)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(obs, indent=2))


if __name__ == "__main__":
    main()
