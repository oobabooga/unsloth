#!/usr/bin/env python3
"""Probe (zoo#3331): float32 gated delta through transformers 5.26's kernels hub ``Func`` on a real gfx11 GPU.

Builds one venv per job (ROCm torch for this GPU, transformers 5.26.0, kernels, fla), then in a child process
with the state's checkout first on PYTHONPATH: run unsloth_zoo's patch_vendor_fla(), import the qwen3_5 / qwen3_next
modeling modules, and call their torch_chunk_gated_delta_rule (the Func) in float32 and bfloat16 on the GPU.
Observes only; criteria/gdn_fp32_recursion.py judges.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_CHILD = r'''
import inspect, json, os, sys, time, traceback
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
out = {"cases": {}}
def dump():
    with open(sys.argv[1] + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
try:
    import torch, transformers, importlib
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    out["transformers"] = transformers.__version__
    out["arch"] = torch.cuda.get_device_properties(0).gcnArchName if torch.cuda.is_available() else None
    import unsloth_zoo
    import fla.ops.gated_delta_rule
    from unsloth_zoo.temporary_patches import fla_vendor as fv
    out["zoo_file"] = fv.__file__
    fv.patch_vendor_fla()
    out["has_plain_reference"] = hasattr(fv, "_plain_reference")
    dump()
    for model in ("qwen3_5", "qwen3_next"):
        mod = importlib.import_module(f"transformers.models.{model}.modeling_{model}")
        ref = mod.torch_chunk_gated_delta_rule
        fwd = getattr(type(ref), "forward", None)
        cells = dict(zip(getattr(getattr(fwd, "__code__", None), "co_freevars", ()), getattr(fwd, "__closure__", None) or ()))
        plain = inspect.unwrap(cells["func"].cell_contents) if "func" in cells else inspect.unwrap(ref)
        torch.manual_seed(0)
        B, T, H, D = 1, 96, 2, 32
        base = [torch.randn(B, T, H, D) for _ in range(3)]
        g = -torch.rand(B, T, H)
        beta = torch.rand(B, T, H)
        want, _ = plain(*[t.double() for t in base], g=g.double(), beta=beta.double(), use_qk_l2norm_in_kernel=True)
        for dtype in ("float32", "bfloat16"):
            dt = getattr(torch, dtype)
            case = {"ref_type": type(ref).__name__}
            calls0 = fv._rocm_fp32_state["calls"]
            t0 = time.time()
            try:
                o, _ = ref(*[t.to("cuda", dt) for t in base], g=g.to("cuda", dt), beta=beta.to("cuda", dt),
                           use_qk_l2norm_in_kernel=True)
                torch.cuda.synchronize()
                o = o.double().cpu()
                case.update(ok=True, finite=bool(torch.isfinite(o).all()),
                            max_abs_err=float((o - want).abs().max()))
            except BaseException as e:
                case.update(ok=False, error_type=type(e).__name__, error=str(e)[:300],
                            tb=traceback.format_exc()[-1500:])
            case["seconds"] = round(time.time() - t0, 3)
            case["torch_path_calls"] = fv._rocm_fp32_state["calls"] - calls0
            out["cases"][f"{model}:{dtype}"] = case
            dump()
except BaseException as e:
    out["setup_error"] = f"{type(e).__name__}: {e}"
    out["setup_tb"] = traceback.format_exc()[-2000:]
dump()
'''


def _run(cmd, log, env=None, timeout=3600):
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(map(str, cmd)) + "\n")
        fh.flush()
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode


def build_env(root: Path, gfx: str, log: Path) -> tuple[Path | None, str]:
    py = root / "venv" / "bin" / "python"
    done = root / "READY"
    if done.is_file() and py.is_file():
        return py, "reused"
    root.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PIP_CONSTRAINT", "UV_CONSTRAINT")}
    env.setdefault("UV_CACHE_DIR", str(Path.home() / ".cache" / "uv"))
    if uv is None:
        boot = root / "boot"
        if _run([sys.executable, "-m", "venv", str(boot)], log, env) != 0 or \
                _run([str(boot / "bin" / "python"), "-m", "pip", "install", "-q", "uv"], log, env) != 0:
            return None, "no uv"
        uv = str(boot / "bin" / "uv")
    if _run([uv, "venv", "-q", "--python", sys.executable, str(root / "venv")], log, env) != 0:
        return None, "uv venv failed"
    env["VIRTUAL_ENV"] = str(root / "venv")
    # Exact local version: the runners' uv.toml mirror otherwise wins with PyPI's CUDA torch 2.11.0.
    if _run([uv, "pip", "install", "torch==2.11.0+rocm7.13.0", "--default-index", f"https://repo.amd.com/rocm/whl/{gfx}/",
             "--index", "https://pypi.org/simple", "--index-strategy", "unsafe-best-match"], log, env) != 0:
        return None, "torch install failed"
    if _run([str(py), "-c", "import torch, sys; sys.exit(0 if torch.version.hip else 1)"], log, env) != 0:
        return None, "torch is not a ROCm build"
    cons = root / "constraints.txt"
    lib = Path(__file__).resolve().parents[1] / "lib" / "constraints.py"
    if _run([str(py), str(lib), "--out", str(cons)], log, env) != 0:
        return None, "constraints failed"
    env["UV_CONSTRAINT"] = str(cons)
    # unsloth_zoo's runtime deps (the state checkout shadows the package), unsloth only for zoo's import guard.
    if _run([uv, "pip", "install", "unsloth_zoo", "--extra-index-url", "https://pypi.org/simple"], log, env) != 0 or \
            _run([uv, "pip", "install", "--no-deps", "unsloth", "--extra-index-url", "https://pypi.org/simple"], log, env) != 0:
        return None, "unsloth_zoo deps install failed"
    if _run([uv, "pip", "install", "transformers==5.26.0", "kernels==0.19.1", "flash-linear-attention==0.6.1",
             "fla-core==0.6.1", "--extra-index-url", "https://pypi.org/simple"], log, env) != 0:
        return None, "transformers / fla install failed"
    done.write_text("ok", encoding="utf-8")
    return py, "built"


def kfd_gfx() -> str:
    for p in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties")):
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                k, _, v = line.partition(" ")
                if k == "gfx_target_version" and int(v) > 0:
                    v = int(v)
                    return f"gfx{v // 10000}{(v // 100) % 100:x}{v % 100:x}"
        except Exception:
            continue
    return "gfx1151"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp") / "gdn_env"
    log = args.out.parent / f"gdn_env_{args.state}.log"
    gfx = kfd_gfx()
    obs: dict = {"kfd_gfx": gfx}
    try:
        py, how = build_env(work, gfx, log)
    except Exception as e:  # noqa: BLE001
        py, how = None, f"{type(e).__name__}: {e}"
    obs["env"] = how
    if py is None:
        args.out.write_text(json.dumps(obs), encoding="utf-8")
        return 0
    child_out = args.out.parent / f"child_{args.state}.json"
    child_out.unlink(missing_ok=True)
    script = args.out.parent / "gdn_child.py"
    script.write_text(_CHILD, encoding="utf-8")
    env = dict(os.environ)
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    try:
        rc = _run([str(py), str(script), str(child_out)], args.out.parent / f"child_{args.state}.log", env, 1200)
    except subprocess.TimeoutExpired:
        rc = "timeout"
    obs["child_rc"] = rc
    if child_out.is_file():
        obs.update(json.loads(child_out.read_text(encoding="utf-8")))
    args.out.write_text(json.dumps(obs), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
