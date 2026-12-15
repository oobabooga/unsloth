#!/usr/bin/env python3
"""AMDG child: ROCm build identity and ROCm gate decisions, one process. JSON to --out.

--sim none    the real wheel as installed
--sim sdk     torch.version.hip forced to None before any Unsloth import (a build that carries ROCm only in the
              +rocm version tag), the GPU untouched
--fake-arch   report this gcnArchName (and its capability) for every device, before any Unsloth import
--which       zoo: unsloth_zoo gates; core: unsloth gates (imports unsloth); identity: identity only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--sim", default = "none", choices = ("none", "sdk"))
ap.add_argument("--fake-arch", default = "")
ap.add_argument("--which", default = "identity", choices = ("identity", "zoo", "core"))
args = ap.parse_args()
res: dict = {"sim": args.sim, "fake_arch": args.fake_arch, "which": args.which, "errors": {}}


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = repr)


def rec(name, fn):
    try:
        v = fn()
        if isinstance(v, (set, frozenset, tuple)):
            v = sorted(v) if isinstance(v, (set, frozenset)) else list(v)
        res[name] = v
    except BaseException as e:  # noqa: BLE001
        res["errors"][name] = f"{type(e).__name__}: {e}"[:400]


import torch  # noqa: E402

ident = {
    "torch.__version__": str(torch.__version__),
    "torch.version.__version__": getattr(torch.version, "__version__", None),
    "torch.version.hip": getattr(torch.version, "hip", "MISSING"),
    "torch.version.cuda": getattr(torch.version, "cuda", "MISSING"),
    "torch.version.git_version": getattr(torch.version, "git_version", None),
    "python": sys.version.split()[0],
    "platform": sys.platform,
    "torch_file": torch.__file__,
}
try:
    ident["cuda_available"] = torch.cuda.is_available()
    ident["device_name"] = torch.cuda.get_device_name(0)
    p = torch.cuda.get_device_properties(0)
    ident["gcnArchName"] = getattr(p, "gcnArchName", None)
    ident["capability"] = list(torch.cuda.get_device_capability(0))
except BaseException as e:  # noqa: BLE001
    ident["device_error"] = repr(e)
res["identity"] = ident


def _by_path(tag, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


for _tag, _env, _rel in (("zoo", "AMDG_ZOO_DIR", "unsloth_zoo/rocm_build.py"), ("core", "AMDG_CORE_DIR", "unsloth/rocm_build.py")):
    _d = os.environ.get(_env)
    if _d:
        try:
            _m = _by_path(f"_amdg_{_tag}_rocm_build", os.path.join(_d, _rel))
            ident[f"{_tag}.is_rocm_torch"] = _m.is_rocm_torch(torch)
            ident[f"{_tag}.rocm_version"] = _m.rocm_version(torch) if hasattr(_m, "rocm_version") else "absent"
        except BaseException as e:  # noqa: BLE001
            ident[f"{_tag}.error"] = repr(e)[:300]

if args.sim == "sdk":
    torch.version.hip = None
    res["sim_version_tag"] = getattr(torch.version, "__version__", None)

if args.fake_arch:
    _real_props = torch.cuda.get_device_properties
    cap = (12, 0) if args.fake_arch.startswith("gfx12") else (11, 0)

    class _Props:
        def __init__(self, real):
            self._real = real

        def __getattr__(self, name):
            return getattr(self._real, name)

        gcnArchName = args.fake_arch
        major, minor = cap

    torch.cuda.get_device_properties = lambda *a, **k: _Props(_real_props(*a, **k))
    torch.cuda.get_device_capability = lambda *a, **k: cap

dev = torch.device("cuda", 0)

if args.which == "zoo":
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth_zoo import rocm_build
    res["unsloth_zoo_file"] = sys.modules["unsloth_zoo"].__file__
    rec("zoo.is_rocm_torch", lambda: rocm_build.is_rocm_torch(torch))
    rec("zoo.rocm_version", lambda: rocm_build.rocm_version(torch))

    def _ktail():
        from unsloth_zoo import rocm_gemm_ktail as m
        return sorted(m.KTAIL_DEVICES)
    rec("ktail.KTAIL_DEVICES", _ktail)

    def _ktail_pad():
        from unsloth_zoo import rocm_gemm_ktail as m
        return m.ktail_pad(torch.empty(1, device = dev))
    rec("ktail.ktail_pad(cuda:0)", _ktail_pad)

    def _gc():
        from unsloth_zoo.gradient_checkpointing import _fp8_device_capable
        return _fp8_device_capable(dev)
    rec("gc._fp8_device_capable", _gc)

    def _tkc():
        from unsloth_zoo import triton_kernels_compat as m
        return [m._matmul_ogs_device_supported(dev), m._device_capability(dev)]
    rec("tkc.[ogs_supported, device_capability]", _tkc)

    def _tfl():
        from unsloth_zoo import triton_fast_launch as m
        return m._ENABLED
    rec("tfl._ENABLED", _tfl)

    def _idv():
        from unsloth_zoo import integrated_device as m
        return [m._is_hip_build(), m._hip_version_at_least(6, 2), m.device_is_integrated_part(0)]
    rec("idv.[is_hip_build, hip>=6.2, integrated(0)]", _idv)

    def _dt():
        from unsloth_zoo import device_type as m
        out = [m.is_hip()]
        for n in ("get_device_type", "get_amd_attention_implementation", "get_recommended_attn_implementation"):
            f = getattr(m, n, None)
            try:
                out.append([n, f() if callable(f) else "absent"])
            except BaseException as e:  # noqa: BLE001
                out.append([n, f"{type(e).__name__}: {e}"[:200]])
        return out
    rec("dt.[is_hip, ...]", _dt)

elif args.which == "core":
    os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
    try:
        import unsloth  # noqa: F401
        res["unsloth_file"] = unsloth.__file__
    except BaseException as e:  # noqa: BLE001
        res["errors"]["import unsloth"] = f"{type(e).__name__}: {e}"[:600]
        res["import_tb"] = traceback.format_exc()[-3000:]

    def _rb():
        from unsloth import rocm_build as m
        return [m.is_rocm_torch(torch), m.rocm_version(torch) if hasattr(m, "rocm_version") else "absent"]
    rec("core.rocm_build.[is_rocm_torch, rocm_version]", _rb)

    def _dt():
        from unsloth import device_type as m
        return [m.is_hip(), getattr(m, "DEVICE_TYPE", None)]
    rec("core.device_type.[is_hip, DEVICE_TYPE]", _dt)

    def _ad():
        from unsloth.utils import attention_dispatch as m
        return [m._ROCM_SDPA_GUARD, m._LOWER_RIGHT_BIAS_OK]
    rec("core.attention_dispatch.[_ROCM_SDPA_GUARD, _LOWER_RIGHT_BIAS_OK]", _ad)

    def _sdpa():
        from unsloth.utils.rocm_sdpa_check import rocm_sdpa_verdict
        v = rocm_sdpa_verdict(0)
        return {k: v.get(k) for k in ("source", "flash", "efficient")}
    rec("core.rocm_sdpa_verdict", _sdpa)

    def _rl():
        from unsloth.models.rl import _async_distill_bf16_fp32_gemm
        return _async_distill_bf16_fp32_gemm(0)
    rec("core.rl._async_distill_bf16_fp32_gemm(0)", _rl)

    def _fi():
        from unsloth.utils.flash_impl import _device_majors
        return _device_majors()
    rec("core.flash_impl._device_majors", _fi)

    def _moe():
        from unsloth.models.remote_moe_shims import _grouped_mm_candidates
        w = torch.empty(2, 8, 8, device = dev, dtype = torch.bfloat16)
        return [getattr(f, "__name__", repr(f)) for f in _grouped_mm_candidates(w)]
    rec("core.remote_moe_shims._grouped_mm_candidates", _moe)

dump()
