#!/usr/bin/env python3
"""Probe: a REAL pending HIP runtime error (hipErrorOutOfMemory left by a refused hipMalloc, the way Triton's HIP
launcher leaves it) followed by a Triton-style refusal from the Studio ROCm conv3d launch / the MiniMax-H3 fused
decoder guard. Observes, per scenario in its own subprocess:

  calib    : hipMalloc(huge) return code, hipPeekAtLastError right after, and whether the next torch launch raises
  engaged  : the conv3d wrapper really routes a real Conv3d to the vendored Triton kernel (COUNTS["routed"])
  conv     : injected refusal; forward exception, pending error after the forward, next launch error, output == F.conv3d
  h3_full  : H3 _guarded with "Triton Error [HIP]: Code: 2 ... out of memory"
  h3_short : H3 _guarded with only "hipErrorOutOfMemory"

Writes JSON to --out only. Pairs with criteria/hip_pending_oom.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
import types
from pathlib import Path

HUGE = [1 << 44, 1 << 42, 1 << 40]
REFUSAL = "Triton Error [HIP]:  Code: 2, Messsage: out of memory"


def _hip_lib():
    import ctypes

    import torch

    path = None
    if sys.platform == "win32":
        import ctypes.wintypes as wt

        k32 = ctypes.WinDLL("kernel32", use_last_error = True)
        psapi = ctypes.WinDLL("psapi", use_last_error = True)
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.EnumProcessModules.argtypes = [wt.HANDLE, ctypes.POINTER(wt.HMODULE), wt.DWORD,
                                             ctypes.POINTER(wt.DWORD)]
        k32.GetModuleFileNameW.argtypes = [wt.HMODULE, wt.LPWSTR, wt.DWORD]
        arr = (wt.HMODULE * 4096)()
        needed = wt.DWORD()
        psapi.EnumProcessModules(k32.GetCurrentProcess(), arr, ctypes.sizeof(arr), ctypes.byref(needed))
        for i in range(min(4096, needed.value // ctypes.sizeof(wt.HMODULE))):
            buf = ctypes.create_unicode_buffer(1024)
            k32.GetModuleFileNameW(arr[i], buf, 1024)
            base = os.path.basename(buf.value).lower()
            if base.startswith("amdhip64") and base.endswith(".dll"):
                path = buf.value
                break
        lib = ctypes.CDLL(path) if path else None
    else:
        try:
            with open("/proc/self/maps", encoding = "utf-8") as f:
                for line in f:
                    if "libamdhip64.so" in line:
                        path = line.split()[-1]
                        break
        except OSError:
            pass
        lib = ctypes.CDLL(path) if path else ctypes.CDLL(torch._C.__file__)
    if lib is None:
        return None, None
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipMalloc.restype = ctypes.c_int
    lib.hipPeekAtLastError.argtypes = []
    lib.hipPeekAtLastError.restype = ctypes.c_int
    lib.hipGetLastError.argtypes = []
    lib.hipGetLastError.restype = ctypes.c_int
    return lib, path


def _module_of(fn) -> str | None:
    """File of the shared library that holds the ctypes function ``fn``."""
    import ctypes

    try:
        addr = ctypes.cast(fn, ctypes.c_void_p).value
        if sys.platform == "win32":
            import ctypes.wintypes as wt

            k32 = ctypes.WinDLL("kernel32", use_last_error = True)
            k32.GetModuleHandleExW.argtypes = [wt.DWORD, ctypes.c_void_p, ctypes.POINTER(wt.HMODULE)]
            k32.GetModuleFileNameW.argtypes = [wt.HMODULE, wt.LPWSTR, wt.DWORD]
            h = wt.HMODULE()
            # FROM_ADDRESS | UNCHANGED_REFCOUNT
            if not k32.GetModuleHandleExW(0x4 | 0x2, ctypes.c_void_p(addr), ctypes.byref(h)):
                return None
            buf = ctypes.create_unicode_buffer(1024)
            k32.GetModuleFileNameW(h, buf, 1024)
            return buf.value

        class DlInfo(ctypes.Structure):
            _fields_ = [("dli_fname", ctypes.c_char_p), ("dli_fbase", ctypes.c_void_p),
                        ("dli_sname", ctypes.c_char_p), ("dli_saddr", ctypes.c_void_p)]

        libc = ctypes.CDLL(None)
        libc.dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
        info = DlInfo()
        if libc.dladdr(ctypes.c_void_p(addr), ctypes.byref(info)) and info.dli_fname:
            return info.dli_fname.decode(errors = "replace")
    except Exception as e:  # noqa: BLE001
        return f"unresolved: {_err(e)}"
    return None


class Injector:
    def __init__(self, lib):
        self.lib = lib
        self.calls = []

    def __call__(self) -> None:
        import ctypes

        rc = None
        for size in HUGE:
            p = ctypes.c_void_p()
            rc = self.lib.hipMalloc(ctypes.byref(p), size)
            if rc != 0:
                break
        self.calls.append({"hipMalloc_rc": rc, "peek_after_malloc": self.lib.hipPeekAtLastError()})


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:300]}"


def _next_launch(torch, obs: dict, lib) -> None:
    obs["pending_after"] = lib.hipPeekAtLastError()
    try:
        y = torch.arange(1024, device = "cuda", dtype = torch.float32) * 2
        obs["next_launch_sum"] = float(y.sum().item())
        torch.cuda.synchronize()
        obs["next_launch_error"] = None
    except Exception as e:  # noqa: BLE001
        obs["next_launch_error"] = _err(e)
    obs["pending_after_next_launch"] = lib.hipPeekAtLastError()


def _conv_setup(torch, R, injector):
    os.environ[R.ENABLE_ENV] = "1"
    os.environ[R.SELFCHECK_ENV] = "0"
    os.environ[R.PREBUILD_ENV] = "0"
    real = R._kernels()

    class Proxy:
        inject = False

        def __getattr__(self, name):
            if real is not None:
                return getattr(real, name)
            if name == "_resolve_route":
                return lambda *a, **k: types.SimpleNamespace(name = "GENERAL")
            if name == "_out_dhw":
                return lambda D, H, W, T, Rr, S, st, p, d: tuple(
                    (n + 2 * pp - dd * (k - 1) - 1) // s + 1
                    for n, k, s, pp, dd in zip((D, H, W), (T, Rr, S), st, p, d))
            raise AttributeError(name)

        def conv3d(self, *a, **k):
            if self.inject:
                self.injected = getattr(self, "injected", 0) + 1
                injector()
                raise RuntimeError(REFUSAL)
            if real is None:
                raise RuntimeError("no vendored Triton conv3d here")
            return real.conv3d(*a, **k)

    proxy = Proxy()
    R._STATE["mod"] = proxy
    vae = torch.nn.Module()
    vae.conv = torch.nn.Conv3d(16, 16, 3, padding = 1).to("cuda", torch.bfloat16)
    vae.requires_grad_(False)
    n = R.install(vae)
    return real, proxy, vae, n


def scenario(name: str, backend: Path) -> dict:
    sys.path.insert(0, str(backend))
    import torch

    obs: dict = {"scenario": name}
    torch.manual_seed(0)
    _ = (torch.ones(8, device = "cuda") + 1).sum().item()  # HIP runtime + context up
    lib, path = _hip_lib()
    obs["hip_lib"] = path
    if lib is None:
        obs["error"] = "no HIP runtime library found in the process"
        return obs
    injector = Injector(lib)
    try:
        from core.inference import host_pinning

        fn = host_pinning._resolve_get_last_error()
        obs["host_pinning_resolver_found"] = fn is not None
        if fn is not None:
            obs["host_pinning_resolver_path"] = _module_of(fn)
    except Exception as e:  # noqa: BLE001
        obs["host_pinning_resolver_found"] = None
        obs["host_pinning_error"] = _err(e)
    lib.hipGetLastError()  # start clean
    if name == "calib":
        injector()
        obs.update(injector.calls[-1])
        _next_launch(torch, obs, lib)
        return obs
    if name in ("engaged", "conv"):
        from core.inference import diffusion_rocm_triton_conv3d as R

        import torch.nn.functional as F

        real, proxy, vae, n = _conv_setup(torch, R, injector)
        obs["triton_kernels_loaded"] = real is not None
        obs["import_error"] = R._STATE.get("import_error")
        obs["installed"] = n
        x = torch.randn(1, 16, 4, 16, 16, device = "cuda", dtype = torch.bfloat16)
        with torch.no_grad():
            ref = F.conv3d(x, vae.conv.weight, vae.conv.bias, padding = 1)
            torch.cuda.synchronize()
            if name == "engaged":
                R.reset_counts()
                y = vae.conv(x)
                torch.cuda.synchronize()
                obs["counts"] = dict(R.COUNTS)
                obs["max_abs_diff_vs_conv3d"] = float((y.float() - ref.float()).abs().max().item())
                obs["ref_max_abs"] = float(ref.float().abs().max().item())
                return obs
            R.reset_counts()
            proxy.inject = True
            out = None
            try:
                out = vae.conv(x)
                obs["forward_error"] = None
            except Exception as e:  # noqa: BLE001
                obs["forward_error"] = _err(e)
            proxy.inject = False
            _next_launch(torch, obs, lib)  # peek first: nothing else launched since the forward
            obs["injected_calls"] = getattr(proxy, "injected", 0)
            obs["inject"] = injector.calls
            obs["counts"] = dict(R.COUNTS)
            if out is not None:
                try:
                    obs["output_equal"] = bool(torch.equal(out, ref))
                    obs["max_abs_diff_vs_conv3d"] = float((out.float() - ref.float()).abs().max().item())
                except Exception as e:  # noqa: BLE001
                    obs["compare_error"] = _err(e)
        return obs
    if name in ("h3_full", "h3_short"):
        from core.inference import video_minimax_h3_vae as H

        msg = REFUSAL if name == "h3_full" else "hipErrorOutOfMemory"
        calls = {"fast": 0, "stock": 0}

        def fast(self, x):
            calls["fast"] += 1
            injector()
            raise RuntimeError(msg)

        def stock(self, x):
            calls["stock"] += 1
            y = x * 2
            torch.cuda.synchronize()
            return y

        fwd = H._guarded(fast, stock, "probe")
        obj = types.SimpleNamespace()
        x = torch.randn(64, device = "cuda")
        try:
            fwd(obj, x)
            obs["guard_error"] = None
        except Exception as e:  # noqa: BLE001
            obs["guard_error"] = _err(e)
        _next_launch(torch, obs, lib)
        obs["calls"] = calls
        obs["fast_failed_flag"] = bool(getattr(obj, "_unsloth_fast_failed", False))
        obs["inject"] = injector.calls
        return obs
    obs["error"] = f"unknown scenario {name}"
    return obs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--scenario", default = None)
    args = ap.parse_args()
    backend = args.checkout / "studio" / "backend"
    if args.scenario:
        try:
            obs = scenario(args.scenario, backend)
        except Exception as e:  # noqa: BLE001
            obs = {"scenario": args.scenario, "error": _err(e), "tb": traceback.format_exc()[-2000:]}
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0

    obs: dict = {"state": args.state}
    try:
        import torch

        obs["hip"] = getattr(torch.version, "hip", None)
        obs["torch"] = torch.__version__
        obs["cuda_available"] = torch.cuda.is_available()
        if obs["cuda_available"]:
            obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        try:
            import triton

            obs["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            obs["triton"] = None
            obs["triton_error"] = _err(e)
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = _err(e)
    for name in ("calib", "engaged", "conv", "h3_full", "h3_short"):
        sub = args.out.with_name(f"{args.out.stem}.{name}.json")
        sub.unlink(missing_ok = True)
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", args.state,
                                "--checkout", str(args.checkout), "--out", str(sub), "--scenario", name],
                               capture_output = True, text = True, timeout = 900)
            res = json.loads(sub.read_text(encoding = "utf-8")) if sub.exists() else {"error": "no output"}
            res["rc"] = p.returncode
            if p.returncode != 0 or "error" in res:
                res["stderr_tail"] = (p.stderr or "")[-1500:]
        except Exception as e:  # noqa: BLE001
            res = {"error": _err(e)}
        obs[name] = res
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
