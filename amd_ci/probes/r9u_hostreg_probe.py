#!/usr/bin/env python3
"""R9u probe: can HIP register a file-backed mapping of a safetensors file (hipHostRegister) and let the GPU read
it in place through hipHostGetDevicePointer, and is that faster than the copy placement Studio does today?

Observes only (criteria/r9u_hostreg.py is DIAGNOSTIC). Self-contained: needs torch + numpy, writes a synthetic
safetensors file (--gib, default 2) under --dir, no model download, no Studio import.

Per repeat (fresh mapping each time, so the page-table cost of a new process is paid every time):
  copy:   numpy memmap of the file -> per-tensor .to('cuda') (Studio's stock path), sync.
  reg:    hipHostRegister of the whole mapping (each flag variant until one works), hipHostGetDevicePointer,
          wrap as a cuda tensor via __cuda_array_interface__, GPU checksum (= first full read in place),
          then a device copy from the mapped view (register + D2D placement), then hipHostUnregister.
GPU checksum (int32 words summed in int64) is compared with a CPU checksum of the same bytes.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

MIB = 1 << 20
FLAG_NAMES = {0: "Default", 1: "Portable", 2: "Mapped", 4: "IoMemory", 8: "ReadOnly"}


def _flags(v: int) -> str:
    return "|".join(n for b, n in FLAG_NAMES.items() if b and v & b) or "Default"


def write_safetensors(path: Path, n_tensors: int, tensor_bytes: int) -> dict:
    import numpy as np

    header = {}
    off = 0
    for i in range(n_tensors):
        n = tensor_bytes // 2
        header[f"w{i:04d}"] = {"dtype": "BF16", "shape": [n], "data_offsets": [off, off + tensor_bytes]}
        off += tensor_bytes
    hb = json.dumps(header).encode()
    pad = (-(8 + len(hb))) % 4096  # data section page aligned (real files are 8-aligned; keeps the probe simple)
    hb += b" " * pad
    rng = np.random.default_rng(1234)
    t0 = time.perf_counter()
    with open(path, "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        chunk = 64 * MIB
        left = off
        while left:
            k = min(chunk, left)
            f.write(rng.integers(0, 256, size = k, dtype = np.uint8).tobytes())
            left -= k
    return {"data_start": 8 + len(hb), "data_bytes": off, "write_s": time.perf_counter() - t0,
            "names": list(header), "header": header}


def find_hip_lib(torch) -> str | None:
    """The HIP runtime torch already loaded (same instance => same context)."""
    if sys.platform == "win32":
        try:
            psapi = ctypes.WinDLL("psapi")
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            hproc = k32.GetCurrentProcess()
            arr = (ctypes.c_void_p * 2048)()
            need = ctypes.c_ulong()
            psapi.EnumProcessModules.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                                                 ctypes.POINTER(ctypes.c_ulong)]
            psapi.GetModuleFileNameExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong]
            if psapi.EnumProcessModules(hproc, arr, ctypes.sizeof(arr), ctypes.byref(need)):
                for i in range(need.value // ctypes.sizeof(ctypes.c_void_p)):
                    buf = ctypes.create_unicode_buffer(1024)
                    psapi.GetModuleFileNameExW(hproc, arr[i], buf, 1024)
                    if os.path.basename(buf.value).lower().startswith("amdhip64"):
                        return buf.value
        except Exception:  # noqa: BLE001
            pass
        roots = [Path(torch.__file__).parent.parent, Path(sys.prefix)]
        for r in roots:
            for p in r.rglob("amdhip64*.dll"):
                return str(p)
        return None
    try:
        with open("/proc/self/maps", encoding = "utf-8") as f:
            for line in f:
                if "libamdhip64" in line:
                    return line.split()[-1]
    except OSError:
        pass
    return None


class CAI:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, True), "version": 2}


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int32),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManaged(ctypes.Structure):
    pass


_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManaged))
_DLManaged._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _DELETER)]
_KEEP: list = []


def _dlpack_wrap(torch, ptr: int, nbytes: int):
    shape = (ctypes.c_int64 * 1)(nbytes)
    strides = (ctypes.c_int64 * 1)(1)
    dev_type = 10 if getattr(torch.version, "hip", None) else 2  # kDLROCM / kDLCUDA
    mt = _DLManaged()
    mt.dl_tensor = _DLTensor(ptr, _DLDevice(dev_type, torch.cuda.current_device()), 1, _DLDataType(1, 8, 1),
                             shape, strides, 0)
    mt.manager_ctx = None
    mt.deleter = _DELETER(0)
    _KEEP.extend([shape, strides, mt])
    new = ctypes.pythonapi.PyCapsule_New
    new.restype = ctypes.py_object
    new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    cap = new(ctypes.addressof(mt), b"dltensor", None)
    from torch.utils.dlpack import from_dlpack

    return from_dlpack(cap)


_WRAP_ROUTE: dict = {}


def wrap_device(torch, ptr: int, nbytes: int):
    """A uint8 cuda tensor over device pointer ``ptr``: __cuda_array_interface__ first, DLPack capsule fallback."""
    errs = []
    for route in ([_WRAP_ROUTE["ok"]] if "ok" in _WRAP_ROUTE else ["cai", "dlpack"]):
        try:
            if route == "cai":
                t = torch.as_tensor(CAI(ptr, nbytes), device = "cuda")
            else:
                t = _dlpack_wrap(torch, ptr, nbytes)
            if t.device.type != "cuda" or t.numel() != nbytes or t.data_ptr() != ptr:
                raise RuntimeError(f"bad wrap {t.device} {t.numel()} {t.data_ptr():#x} != {ptr:#x}")
            _WRAP_ROUTE["ok"] = route
            return t, route, errs
        except Exception as e:  # noqa: BLE001
            errs.append(f"{route}: {type(e).__name__}: {e}"[:400])
    raise RuntimeError("; ".join(errs))


def gpu_checksum(torch, t) -> int:
    w = t.view(torch.int32)
    tot = torch.zeros((), dtype = torch.int64, device = t.device)
    step = 64 * MIB
    for s in range(0, w.numel(), step):
        tot += w[s:s + step].sum(dtype = torch.int64)
    return int(tot.item())


def cpu_checksum(np, arr) -> int:
    w = arr.view(np.int32)
    tot = 0
    step = 64 * MIB
    for s in range(0, w.size, step):
        tot += int(w[s:s + step].sum(dtype = np.int64))
    return tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "probe")
    ap.add_argument("--checkout", default = ".")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--dir", default = None)
    ap.add_argument("--gib", type = float, default = 2.0)
    ap.add_argument("--tensors", type = int, default = 256)
    ap.add_argument("--repeats", type = int, default = 3)
    ap.add_argument("--cpu-dry-run", action = "store_true", help = "no GPU: exercise file + CPU paths only")
    args, _ = ap.parse_known_args()

    obs: dict = {"state": args.state, "platform": sys.platform, "steps": []}

    def save():
        args.out.parent.mkdir(parents = True, exist_ok = True)
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    try:
        import numpy as np
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        gpu = torch.cuda.is_available() and not args.cpu_dry_run
        obs["gpu"] = gpu
        if gpu:
            p = torch.cuda.get_device_properties(0)
            obs["device"] = torch.cuda.get_device_name(0)
            obs["arch"] = getattr(p, "gcnArchName", None)
            obs["is_integrated"] = getattr(p, "is_integrated", None)
            obs["total_mem_mib"] = p.total_memory // MIB
            torch.zeros(1, device = "cuda")
            torch.cuda.synchronize()
        root = Path(args.dir or os.environ.get("RUNNER_TEMP") or ".") / "r9u_probe"
        root.mkdir(parents = True, exist_ok = True)
        path = root / "synthetic.safetensors"
        tbytes = int(args.gib * (1 << 30)) // args.tensors
        tbytes -= tbytes % 4096
        meta = write_safetensors(path, args.tensors, tbytes)
        obs["file"] = {"bytes": path.stat().st_size, "data_bytes": meta["data_bytes"], "tensors": args.tensors,
                       "tensor_bytes": tbytes, "write_s": round(meta["write_s"], 3)}
        save()
        ds, db = meta["data_start"], meta["data_bytes"]
        # warm page cache + CPU reference checksum
        t0 = time.perf_counter()
        mm0 = np.memmap(path, dtype = np.uint8, mode = "r")
        ref = cpu_checksum(np, mm0[ds:ds + db])
        obs["cpu_checksum"] = ref
        obs["cpu_checksum_s"] = round(time.perf_counter() - t0, 3)
        del mm0
        save()
        if not gpu:
            obs["note"] = "CPU dry run: no GPU arms"
            save()
            return 0

        lib_path = find_hip_lib(torch)
        obs["hip_lib"] = lib_path
        hip = ctypes.CDLL(lib_path) if lib_path else None
        if hip is None:
            obs["error"] = "HIP runtime library not found"
            save()
            return 0
        hip.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        hip.hipHostRegister.restype = ctypes.c_int
        hip.hipHostUnregister.argtypes = [ctypes.c_void_p]
        hip.hipHostUnregister.restype = ctypes.c_int
        hip.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        hip.hipHostGetDevicePointer.restype = ctypes.c_int
        hip.hipGetErrorString.argtypes = [ctypes.c_int]
        hip.hipGetErrorString.restype = ctypes.c_char_p
        hip.hipGetLastError.restype = ctypes.c_int

        def err(rc):
            try:
                return f"{rc} {hip.hipGetErrorString(rc).decode()}"
            except Exception:  # noqa: BLE001
                return str(rc)

        names = meta["names"]
        hdr = meta["header"]

        def arm_copy():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            mm = np.memmap(path, dtype = np.uint8, mode = "c")  # MAP_PRIVATE / copy-on-write like safetensors
            host = {}
            for n in names:
                a, b = hdr[n]["data_offsets"]
                host[n] = torch.from_numpy(mm[ds + a:ds + b]).view(torch.bfloat16)
            t_map = time.perf_counter()
            dev = {n: host[n].to("cuda") for n in names}
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            flat = torch.cat([dev[n].view(torch.uint8) for n in names])
            del dev
            t2 = time.perf_counter()
            ck = gpu_checksum(torch, flat)
            t3 = time.perf_counter()
            r = {"map_s": t_map - t0, "place_s": t1 - t0, "devread_s": t3 - t2, "checksum_ok": ck == ref}
            del flat, host, mm
            torch.cuda.empty_cache()
            return r

        reg_variants = [("ACCESS_READ", 8 | 2), ("ACCESS_READ", 2), ("ACCESS_READ", 0), ("ACCESS_COPY", 2),
                        ("ACCESS_COPY", 0), ("ACCESS_WRITE", 2), ("ACCESS_WRITE", 0)]

        def open_map(kind):
            acc = {"ACCESS_READ": mmap.ACCESS_READ, "ACCESS_COPY": mmap.ACCESS_COPY,
                   "ACCESS_WRITE": mmap.ACCESS_WRITE}[kind]
            f = open(path, "r+b" if kind == "ACCESS_WRITE" else "rb")
            m = mmap.mmap(f.fileno(), 0, access = acc)
            if kind == "ACCESS_READ":
                # read-only buffer: take the address via a numpy view
                addr = np.frombuffer(m, dtype = np.uint8).ctypes.data
            else:
                addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
            return f, m, addr

        def try_register(kind, flags):
            f, m, addr = open_map(kind)
            size = len(m)
            t0 = time.perf_counter()
            rc = hip.hipHostRegister(ctypes.c_void_p(addr), size, flags)
            t_reg = time.perf_counter() - t0
            hip.hipGetLastError()
            return f, m, addr, size, rc, t_reg

        # discovery: which variant registers?
        chosen = None
        for kind, flags in reg_variants:
            step = {"map": kind, "flags": _flags(flags)}
            try:
                f, m, addr, size, rc, t_reg = try_register(kind, flags)
                step.update({"rc": err(rc), "register_s": round(t_reg, 3), "addr_mod_64k": addr % 65536})
                if rc == 0:
                    dptr = ctypes.c_void_p()
                    rc2 = hip.hipHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(addr), 0)
                    step["get_device_pointer"] = err(rc2)
                    step["dptr_eq_hptr"] = (dptr.value == addr)
                    if rc2 == 0:
                        try:
                            t, route, werrs = wrap_device(torch, dptr.value, size)
                            step["wrap"] = f"ok via {route} {t.device} {t.dtype} {t.numel()}"
                            step["wrap_errors"] = werrs
                            t1 = time.perf_counter()
                            ck = gpu_checksum(torch, t[ds:ds + db])
                            step["first_read_s"] = round(time.perf_counter() - t1, 3)
                            step["checksum_ok"] = ck == ref
                            step["gpu_checksum"] = ck
                            del t
                            if chosen is None and ck == ref:
                                chosen = (kind, flags)
                        except Exception as e:  # noqa: BLE001
                            step["wrap"] = f"{type(e).__name__}: {e}"[:500]
                    torch.cuda.synchronize()
                    step["unregister"] = err(hip.hipHostUnregister(ctypes.c_void_p(addr)))
                del m
                f.close()
            except Exception as e:  # noqa: BLE001
                step["exception"] = f"{type(e).__name__}: {e}"[:500]
            obs["steps"].append(step)
            save()
        obs["register_works"] = chosen is not None
        obs["chosen"] = None if chosen is None else {"map": chosen[0], "flags": _flags(chosen[1])}

        def arm_reg():
            kind, flags = chosen
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            f, m, addr, size, rc, t_reg = try_register(kind, flags)
            assert rc == 0, err(rc)
            dptr = ctypes.c_void_p()
            assert hip.hipHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(addr), 0) == 0
            mapped = wrap_device(torch, dptr.value, size)[0]
            views = {}
            for n in names:
                a, b = hdr[n]["data_offsets"]
                views[n] = mapped[ds + a:ds + b].view(torch.bfloat16)
            t_ready = time.perf_counter()  # mapped-in-place placement done (no copy)
            ck = gpu_checksum(torch, mapped[ds:ds + db])
            t_read1 = time.perf_counter()
            gpu_checksum(torch, mapped[ds:ds + db])
            t_read2 = time.perf_counter()
            dev = {n: views[n].clone() for n in names}  # register + D2D placement into VRAM
            torch.cuda.synchronize()
            t_d2d = time.perf_counter()
            del dev, views, mapped
            torch.cuda.synchronize()
            t_u0 = time.perf_counter()
            urc = hip.hipHostUnregister(ctypes.c_void_p(addr))
            t_unreg = time.perf_counter() - t_u0
            del m
            f.close()
            torch.cuda.empty_cache()
            return {"register_s": t_reg, "inplace_ready_s": t_ready - t0, "first_read_s": t_read1 - t_ready,
                    "inplace_place_plus_first_read_s": t_read1 - t0, "second_read_s": t_read2 - t_read1,
                    "d2d_place_s": t_d2d - t_read2, "reg_plus_d2d_s": (t_ready - t0) + (t_d2d - t_read2),
                    "unregister_s": t_unreg, "unregister_rc": err(urc), "checksum_ok": ck == ref}

        reps = {"copy": [], "reg": []}
        arm_copy()  # warm-up (allocator, kernels)
        for i in range(args.repeats):
            for name, fn in (("copy", arm_copy), ("reg", arm_reg)):
                if name == "reg" and chosen is None:
                    continue
                try:
                    reps[name].append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fn().items()})
                except Exception as e:  # noqa: BLE001
                    reps[name].append({"error": f"{type(e).__name__}: {e}"[:500]})
                obs["repeats"] = reps
                save()
        med = {}
        for name, rs in reps.items():
            keys = {k for r in rs for k, v in r.items() if isinstance(v, float)}
            for k in sorted(keys):
                vals = [r[k] for r in rs if isinstance(r.get(k), float)]
                if vals:
                    med[f"{name}.{k}"] = {"median": round(statistics.median(vals), 4),
                                          "spread": round(max(vals) - min(vals), 4), "n": len(vals)}
        obs["median"] = med
        try:
            path.unlink()
        except OSError:
            pass
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
