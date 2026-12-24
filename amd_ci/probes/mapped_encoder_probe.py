#!/usr/bin/env python3
"""Probe: a large safetensors file, held by offload groups the way MiniMax-H3's text encoder is, goes through the
checkout's own read-ahead and keep functions. Every arm is a new process on the same file. Measures free commit memory,
the time of the keep, of three passes over all weights, and how soon the file can be deleted after an unload.
Observes only. Works on Linux too (no commit figure there)."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

WIN = os.name == "nt"
LEAF = 64 << 20


def mem() -> dict:
    if WIN:
        class M(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong) for k in ("tp", "ap", "tc", "ac", "tv", "av", "ax")]
        m = M()
        m.n = ctypes.sizeof(m)
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return {"total": m.tp >> 20, "avail": m.ap >> 20, "commit_free": m.ac >> 20, "commit_limit": m.tc >> 20}
    k = {a: int(b.split()[0]) >> 10 for a, b in (x.split(":", 1) for x in open("/proc/meminfo"))}
    return {"total": k["MemTotal"], "avail": k["MemAvailable"], "commit_free": k["MemAvailable"]}


def private_mib() -> int:
    import psutil
    i = psutil.Process().memory_info()
    return (getattr(i, "private", None) or i.rss) >> 20


def purge(path: str) -> None:
    """Drop the file from the file cache: Windows does so when it is opened unbuffered and nothing maps it."""
    if WIN:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype = ctypes.c_void_p
        k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                  ctypes.c_ulong, ctypes.c_void_p]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k.CreateFileW(path, 0x80000000, 7, None, 3, 0x20000000, None)
        assert h not in (None, ctypes.c_void_p(-1).value), ctypes.get_last_error()
        k.CloseHandle(h)
    else:
        fd = os.open(path, os.O_RDONLY)
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def read_file(path: str) -> float:
    t = time.perf_counter()
    b = bytearray(16 << 20)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(b):
            pass
    return time.perf_counter() - t


class Log:
    def __init__(self):
        self.lines = []

    def _say(self, m, *a):
        self.lines.append(m % a)

    info = warning = _say


def child(a) -> None:
    sys.path.insert(0, os.path.join(a.checkout, "studio", "backend"))
    from types import SimpleNamespace
    import torch
    import core.inference.diffusion_memory as dm
    import core.inference.diffusion_small_host as sh
    import core.inference.video_minimax_h3_te as te
    from safetensors import safe_open

    assert os.path.normcase(os.path.realpath(te.__file__)).startswith(os.path.normcase(os.path.realpath(a.checkout)))
    log, out = Log(), {"arm": a.arm, "before": mem()}
    with safe_open(a.file, framework="pt", device="cpu") as f:
        tensors = [f.get_tensor(k) for k in sorted(f.keys())]

    class Leaf(torch.nn.Module):
        def __init__(self, t):
            super().__init__()
            self.weight = torch.nn.Parameter(t, requires_grad=False)

    model = torch.nn.Module()
    model.language_model = torch.nn.ModuleList([Leaf(t) for t in tensors])
    del tensors
    groups = [SimpleNamespace(modules=[m], parameters=[], buffers=[], onload_leader=m, cpu_param_dict={m.weight: m.weight.data})
              for m in model.language_model]
    dm._offload_groups = lambda _m: groups
    enc = SimpleNamespace(model=model)
    out["mapped"] = mem()
    out["host_ram"], out["host_commit"] = sh.host_ram_mib(), sh.host_commit_mib()
    lows, go = [mem()["commit_free"]], [True]

    def watch():
        while go[0]:
            lows.append(mem()["commit_free"])
            time.sleep(0.02)
    threading.Thread(target=watch, daemon=True).start()
    t0 = time.perf_counter()
    reader = te.start_h3_te_prefetch(enc, logger=log) if a.arm != "cold_no_read_ahead" else None
    if a.arm == "unload_while_reading":
        time.sleep(1.0)
        out["read_before_unload_mib"] = reader.read >> 20 if reader else None
        t0 = time.perf_counter()
        groups.clear()
        enc.model = model = None
        gc.collect()
        while True:
            try:
                with open(a.file, "r+b") as f:   # Windows refuses to shorten a file that is still mapped
                    f.seek(-1, 2)
                    last = f.read(1)
                    f.truncate(os.path.getsize(a.file) - 1)
                    f.seek(0, 2)
                    f.write(last)
                if WIN or reader is None or not reader._thread.is_alive():
                    break
            except OSError as exc:
                out["held"] = str(exc)
            if time.perf_counter() - t0 > 120:
                break
            time.sleep(0.02)
        out["released_after_s"] = round(time.perf_counter() - t0, 2)
        out["lines"] = log.lines
        go[0] = False
        Path(a.out).write_text(json.dumps(out), encoding="utf-8")
        return
    if a.arm == "cold_wait" and reader is not None:
        reader._thread.join()
        out["read_ahead_s"] = round(time.perf_counter() - t0, 2)
    t = time.perf_counter()
    out["copied_mib"] = te.keep_h3_te_resident(enc, logger=log)
    out["keep_s"] = round(time.perf_counter() - t, 2)
    out["kept"], out["private_mib"] = mem(), private_mib()
    buf = torch.empty(LEAF, dtype=torch.int8)
    sums = []
    for n in range(3):   # a prompt reads every weight once, in order
        t, s = time.perf_counter(), 0
        for g in groups:
            host = next(iter(g.cpu_param_dict.values()))
            buf.copy_(host)
            s = (s * 31 + int(buf[::4099].to(torch.int64).sum())) % (1 << 61)
        sums.append(s)
        out[f"pass{n + 1}_s"] = round(time.perf_counter() - t, 2)
    out["total_s"] = round(time.perf_counter() - t0, 2)
    go[0] = False
    out["after"], out["commit_low"], out["sums"], out["lines"] = mem(), min(lows), sums, log.lines
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")


def make(path: str, gib: float) -> None:
    import torch
    from safetensors.torch import save_file
    n = int(gib * 1024) // 64
    save_file({f"l{i:04d}": torch.randint(-127, 127, (LEAF,), dtype=torch.int8) for i in range(n)}, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gib", type=float, default=0)
    ap.add_argument("--arm")
    ap.add_argument("--file")
    a = ap.parse_args()
    if a.arm:
        return child(a)
    a.checkout = os.path.abspath(a.checkout)
    out = {"state": a.state, "arms": {}, "start": mem()}
    tmp = tempfile.mkdtemp(prefix="mapped_enc_", dir=os.environ.get("RUNNER_TEMP") or None)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        free = shutil.disk_usage(tmp).free / 2**30
        ram = out["start"]
        gib = a.gib or min(16.0, free / 3, (ram["avail"] - 0.1 * ram["total"]) / 1024 / 3)
        out["gib"], out["disk_free_gib"] = round(gib, 1), round(free, 1)
        path = os.path.join(tmp, "enc.safetensors")
        r = subprocess.run([sys.executable, __file__, "--state", "make", "--checkout", a.checkout, "--out", "x", "--arm", "make",
                            "--file", path, "--gib", str(gib)], env=env, capture_output=True, text=True, timeout=1800)
        assert r.returncode == 0, r.stderr[-1500:]
        purge(path)
        out["file_cold_s"] = round(read_file(path), 2)
        out["file_warm_s"] = round(read_file(path), 2)
        for rep in range(2):
            for arm in ("warm", "cold", "cold_wait", "cold_no_read_ahead", "unload_while_reading"):
                (read_file if arm == "warm" else purge)(path)
                res = os.path.join(tmp, "r.json")
                r = subprocess.run([sys.executable, __file__, "--state", a.state, "--checkout", a.checkout, "--out", res,
                                    "--arm", arm, "--file", path], env=env, capture_output=True, text=True, timeout=1800)
                key = f"{arm}{rep + 1}"
                out["arms"][key] = (json.loads(Path(res).read_text(encoding="utf-8")) if r.returncode == 0 and os.path.exists(res)
                                    else {"error": f"rc={r.returncode} {r.stderr[-1500:]}"})
                if os.path.exists(res):
                    os.remove(res)
                print(key, json.dumps(out["arms"][key])[:1500], flush=True)
        test = os.path.join(a.checkout, "studio", "backend", "tests", "test_h3_te_windows_mapped.py")
        if os.path.exists(test):
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", "-o", "addopts=", test],
                               cwd=os.path.join(a.checkout, "studio", "backend"), env=dict(env, CUDA_VISIBLE_DEVICES=""),
                               capture_output=True, text=True, timeout=1200)
            out["tests"] = {"rc": r.returncode, "tail": r.stdout[-3000:] + r.stderr[-500:]}
            print(out["tests"]["tail"], flush=True)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {str(exc)[:1500]}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("RESULT", json.dumps(out), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if "--arm" in sys.argv and "make" in sys.argv[sys.argv.index("--arm") + 1:][:1]:
        make(sys.argv[sys.argv.index("--file") + 1], float(sys.argv[sys.argv.index("--gib") + 1]))
    else:
        main()
