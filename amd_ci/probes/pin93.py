#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""pin93.py (issue 28293): how much page-locked host memory does HIP give on Windows, as a share of the RAM? 1 GiB blocks with hipHostMalloc, each written once, until one is refused or slow, or less than 16 GiB of RAM / commit are free. Numbers only; written before the run: a stop near half of the RAM means that Studio must not lock more than that."""
import argparse, ctypes, json, os, sys, time, urllib.request, zipfile
from pathlib import Path
T0 = time.time(); TAG = "b13729-mix-2232914"; ZIP = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-rocm-gfx1151.zip" % (TAG, TAG)
def log(*a): print("[%4ds]" % (time.time() - T0), *a, file=sys.stderr, flush=True)
class PERF(ctypes.Structure): _fields_ = [("cb", ctypes.c_uint32)] + [(n, ctypes.c_size_t) for n in ("ct", "cl", "cp", "pt", "pa", "sc", "kt", "kp", "kn", "page")] + [(n, ctypes.c_uint32) for n in ("h", "p", "t")]
def mem(): p = PERF(); p.cb = ctypes.sizeof(p); ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(p), p.cb); k = p.page / 1048576; return dict(ram=int(p.pa * k), total=int(p.pt * k), commit=int(p.ct * k), limit=int(p.cl * k))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path); ap.add_argument("--cache", type=Path); a = ap.parse_args(); C = a.cache or Path(os.environ.get("AMD_CI_WORK") or a.out.parent) / "pin93"; C.mkdir(parents=True, exist_ok=True); d = C / "pkg"
    if not d.exists(): urllib.request.urlretrieve(ZIP, C / "p.zip"); zipfile.ZipFile(C / "p.zip").extractall(d)
    dll = sorted(d.rglob("amdhip64*.dll")) or sorted(Path(os.environ["SystemRoot"], "System32").glob("amdhip64*.dll")); log([str(x) for x in dll]); os.add_dll_directory(str(dll[0].parent)); h = ctypes.CDLL(str(dll[0])); ctypes.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    f = h.hipHostMalloc; f.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]; o = dict(state=a.state, before=mem(), dll=str(dll[0]), init=h.hipInit(0), flags={})
    for flag in (0,):
        b = mem(); got = []; r = dict(before=b, blocks=0); o["flags"][str(flag)] = r
        while True:
            m = mem()
            if m["ram"] < 16384 or m["limit"] - m["commit"] < 16384: r["stop"] = "guard"; break
            q = ctypes.c_void_p(); t = time.time(); e = f(ctypes.byref(q), 1 << 30, flag); t = time.time() - t
            if e or not q.value: r["stop"] = "refused, error %s" % e; break
            ctypes.memset(q, len(got) + 1, 1 << 30); got.append(q); r["blocks"] = len(got); r.setdefault("s", []).append(round(t, 2)); r["last"] = mem(); a.out.write_text(json.dumps(o, indent=1), encoding="utf-8")
        log(r["blocks"], "GiB", r["stop"], r.get("last"))
        for q in got: h.hipHostFree(q)
        time.sleep(2); r["after"] = mem()
    a.out.write_text(json.dumps(o, indent=1), encoding="utf-8"); log(json.dumps(o)[:1500]); return 0
if __name__ == "__main__": sys.exit(main())
