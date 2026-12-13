#!/usr/bin/env python3
"""Probe (unslothai/unsloth#22854): growing multi-turn chat on Windows HIP under 32 GB-class RAM pressure.

The state picks the llama-server argv Studio produced for the reporter's load (RX 6800 XT 16 GB, 32 GB RAM,
22 GB available, Qwen4-35B-A3B UD-IQ3_XXS, 131072 ctx, q4_0 KV, MTP auto, vision off):
  base = v0.1.933 (LLAMA_MOE_CACHE_MATERIALIZE=0, --cache-ram 8192, --spec-draft-n-max 3)
  head = v0.1.934 (no env: Windows HIP copies the routed experts into RAM, --cache-ram 3598, n-max 2)
Device memory is held down to 16112 MiB free (VRAM ballast) and RAM down to the available figure Studio
planned with (host ballast, page-locked when allowed; when device allocations come out of system RAM,
as on a UMA iGPU, the model's device share is added back so the host pressure matches a dGPU box).
Each turn appends a ~TOK-token chunk; the reply (content + reasoning_content) is replayed as Studio does.
A short title request follows turn 1 (Studio's auto-title). Per turn: prompt_n / cache_n / prompt_ms /
wall, llama-server working set / private commit / page faults, system available RAM / commit, and the
typeperf counters (Pages Input/sec, Available MBytes, Paging File % Usage) over the turn.

Observes only; criteria/i22854_chat_grow.py reports. Stdlib only, Windows (Linux runs without ballast
locking or typeperf). Writes JSON to --out, never to stdout.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import glob
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RELEASE = "b13146-mix-b2e591c"
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/"
SHARDS = ["Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"]
COMMON = ["--parallel", "2", "--flash-attn", "on", "--no-context-shift", "-c", "131072", "--ubatch-size", "1024",
          "--fit", "on", "--metrics", "--kv-unified", "--fit-ctx", "131072", "--fit-target", "992", "--jinja",
          "--verbosity", "4", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0", "--spec-type", "draft-mtp",
          "--spec-draft-sampling", "probabilistic", "--reasoning", "on", "--chat-template-kwargs",
          '{"preserve_thinking": true}', "--ctx-checkpoints", "13", "--no-mmproj-auto", "--moe-cache-mib", "auto"]
ARMS = {
    "base": {"label": "v0.1.933", "args": ["--cache-ram", "8192", "--spec-draft-n-max", "3"], "env": {"LLAMA_MOE_CACHE_MATERIALIZE": "0"}},
    "head": {"label": "v0.1.934", "args": ["--cache-ram", "3598", "--spec-draft-n-max", "2"], "env": {}},
}
TOPICS = ["canals", "bridges", "trade fairs", "aviation", "tides", "glass", "railways", "lighthouses"]
WIN = os.name == "nt"
MiB = 1 << 20


# ---------------------------------------------------------------- memory readers (Windows via ctypes)
class MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


def sysmem() -> dict:
    if WIN:
        m = MEMSTAT(); m.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return {"total_mib": m.ullTotalPhys // MiB, "avail_mib": m.ullAvailPhys // MiB,
                "commit_limit_mib": m.ullTotalPageFile // MiB, "commit_used_mib": (m.ullTotalPageFile - m.ullAvailPageFile) // MiB}
    d = {}
    for line in open("/proc/meminfo", encoding = "utf-8"):
        k, v = line.split(":", 1); d[k] = int(v.split()[0]) // 1024
    return {"total_mib": d["MemTotal"], "avail_mib": d["MemAvailable"], "swap_used_mib": d["SwapTotal"] - d["SwapFree"]}


def procmem(pid: int) -> dict:
    if WIN:
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ
        if not h:
            return {"err": "OpenProcess"}
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
        k32.CloseHandle(h)
        if not ok:
            return {"err": "GetProcessMemoryInfo"}
        return {"ws_mib": c.WorkingSetSize // MiB, "peak_ws_mib": c.PeakWorkingSetSize // MiB,
                "private_mib": c.PrivateUsage // MiB, "faults": c.PageFaultCount}
    d = {}
    try:
        for line in open(f"/proc/{pid}/status", encoding = "utf-8"):
            k, v = line.split(":", 1)
            if k in ("VmRSS", "RssAnon", "RssFile", "VmSwap"):
                d[k] = int(v.split()[0]) // 1024
    except OSError as e:
        d["err"] = str(e)
    return d


# ---------------------------------------------------------------- helpers
def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout = 1800) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 8 << 20)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(20)
        tmp.replace(dest)
    return dest


def bundle(cache: Path) -> Path:
    osn, ext = ("windows", "zip") if WIN else ("linux", "tar.gz")
    out = cache / f"bundle_{osn}"
    if (out / ".done").exists():
        return out
    arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{RELEASE}/app-{RELEASE}-{osn}-x64-rocm-gfx1151.{ext}",
                cache / f"bundle_{osn}.{ext}")
    shutil.rmtree(out, ignore_errors = True); out.mkdir(parents = True)
    if ext == "zip":
        with zipfile.ZipFile(arc) as z:
            z.extractall(out)
    else:
        import tarfile
        with tarfile.open(arc) as t:
            t.extractall(out)
    # the server may sit one level down
    exe = next(iter(glob.glob(str(out / "**" / ("llama-server.exe" if WIN else "llama-server")), recursive = True)), None)
    if exe and Path(exe).parent != out:
        out = Path(exe).parent
        (cache / f"bundle_{osn}" / ".done").write_text(str(out), encoding = "utf-8")
        return out
    (out / ".done").write_text(str(out), encoding = "utf-8")
    return out


def bundle_dir(cache: Path) -> Path:
    b = bundle(cache)
    done = cache / f"bundle_{'windows' if WIN else 'linux'}" / ".done"
    txt = done.read_text(encoding = "utf-8").strip() if done.exists() else ""
    return Path(txt) if txt else b


def doc(ntok: int, seed: int) -> str:
    rnd = random.Random(seed)
    words = ("river stone market lantern copper winter garden signal harbor engine meadow archive pilot thunder violet "
             "canyon ledger orbit timber falcon marble cipher velvet summit quarry beacon the of and to in a was for with").split()
    out = []
    for i in range(int(ntok * 0.72)):
        out.append(rnd.choice(words))
        if i % 15 == 14:
            out[-1] += "."
    return " ".join(out)


def post(port: int, body: dict, timeout: int = 7200) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout = timeout) as r:
        return json.loads(r.read().decode())


BALLAST_VRAM = r'''
import ctypes, glob, os, sys, time
d = sys.argv[1]; target = int(sys.argv[2]) << 20
os.add_dll_directory(d) if hasattr(os, "add_dll_directory") else None
names = glob.glob(os.path.join(d, "amdhip64*.dll")) + glob.glob(os.path.join(d, "libamdhip64.so*")) + glob.glob(os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "System32", "amdhip64*.dll")) + glob.glob("/opt/rocm/lib/libamdhip64.so*")
print("hip lib", names[:3], flush=True)
lib = ctypes.CDLL(names[0])
free, total = ctypes.c_size_t(), ctypes.c_size_t()
lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total))
print("before free=%d total=%d" % (free.value >> 20, total.value >> 20), flush=True)
held = 0
while True:
    lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    need = free.value - target
    if need < (16 << 20): break
    sz = min(256 << 20, need); p = ctypes.c_void_p()
    if lib.hipMalloc(ctypes.byref(p), ctypes.c_size_t(sz)) != 0: print("hipMalloc failed", flush=True); break
    lib.hipMemset(p, 0, ctypes.c_size_t(sz)); held += sz
lib.hipDeviceSynchronize(); lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total))
print("READY held=%d free=%d total=%d" % (held >> 20, free.value >> 20, total.value >> 20), flush=True)
while True: time.sleep(60)
'''

HIP_INFO = r'''
import ctypes, glob, os, sys
d = sys.argv[1]
names = glob.glob(os.path.join(d, "amdhip64*.dll")) + glob.glob(os.path.join(d, "libamdhip64.so*")) + glob.glob(os.path.join(os.environ.get("SystemRoot", "C:/Windows"), "System32", "amdhip64*.dll")) + glob.glob("/opt/rocm/lib/libamdhip64.so*")
lib = ctypes.CDLL(names[0]); free, total = ctypes.c_size_t(), ctypes.c_size_t()
print("lib", names[0], "rc", lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)), "free=%d total=%d" % (free.value >> 20, total.value >> 20))
'''

BALLAST_HOST = r'''
import ctypes, sys, time, os
target = int(sys.argv[1]); C = 256 << 20; held = []
WIN = os.name == "nt"
class M(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("ld", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("x", ctypes.c_ulonglong)]
def avail():
    if WIN:
        m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap >> 20
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"): return int(l.split()[1]) // 1024
locked = 0
if WIN:
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
    want = max(0, avail() - target) << 20
    k32.SetProcessWorkingSetSizeEx(k32.GetCurrentProcess(), ctypes.c_size_t(want + (512 << 20)), ctypes.c_size_t(want + (1024 << 20)), 0)
while avail() - target > 300:
    if WIN:
        p = k32.VirtualAlloc(None, C, 0x3000, 0x04)
        if not p: break
        ctypes.memset(p, 1, C)
        if k32.VirtualLock(ctypes.c_void_p(p), ctypes.c_size_t(C)): locked += C
        held.append(p)
    else:
        import mmap
        m = mmap.mmap(-1, C); m.write(b"\1" * C); held.append(m)
print("READY held=%d locked=%d avail=%d" % (len(held) * 256, locked >> 20, avail()), flush=True)
while True:
    if not locked:
        for p in held:
            if WIN:
                for o in range(0, C, 1 << 16): ctypes.memset(p + o, 2, 1)
    time.sleep(15)
'''


def start_helper(code: str, args: list, log: Path, timeout: int = 900) -> tuple:
    script = log.with_suffix(".py"); script.write_text(code, encoding = "utf-8")
    lf = open(log, "w", encoding = "utf-8")
    p = subprocess.Popen([sys.executable, "-u", str(script), *map(str, args)], stdout = lf, stderr = subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout:
        txt = log.read_text(encoding = "utf-8", errors = "replace")
        if "READY" in txt:
            return p, txt.strip()
        if p.poll() is not None:
            return None, txt.strip()
        time.sleep(2)
    return p, log.read_text(encoding = "utf-8", errors = "replace").strip() + " (no READY)"


def typeperf_start(csvp: Path):
    if not WIN or not shutil.which("typeperf"):
        return None
    ctrs = [r"\Memory\Pages Input/sec", r"\Memory\Page Reads/sec", r"\Memory\Available MBytes", r"\Paging File(_Total)\% Usage",
            r"\Memory\Committed Bytes"]
    return subprocess.Popen(["typeperf", *ctrs, "-si", "1", "-o", str(csvp), "-f", "CSV", "-y"],
                            stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)


def typeperf_window(csvp: Path, t0: float, t1: float) -> dict:
    """Sum/max of the counters between wall-clock t0 and t1 (typeperf stamps local time)."""
    if not csvp.exists():
        return {}
    try:
        rows = list(csv.reader(open(csvp, encoding = "utf-8", errors = "replace")))
    except Exception as e:
        return {"err": repr(e)}
    out = {"n": 0, "pages_input": 0.0, "page_reads": 0.0, "min_avail_mb": None, "max_pf_pct": None, "max_commit_mib": None}
    for r in rows[1:]:
        try:
            ts = time.mktime(time.strptime(r[0].split(".")[0], "%m/%d/%Y %H:%M:%S"))
        except Exception:
            continue
        if not (t0 - 1 <= ts <= t1 + 1):
            continue
        try:
            v = [float(x) if x.strip() else 0.0 for x in r[1:6]]
        except ValueError:
            continue
        out["n"] += 1; out["pages_input"] += v[0]; out["page_reads"] += v[1]
        out["min_avail_mb"] = v[2] if out["min_avail_mb"] is None else min(out["min_avail_mb"], v[2])
        out["max_pf_pct"] = v[3] if out["max_pf_pct"] is None else max(out["max_pf_pct"], v[3])
        out["max_commit_mib"] = v[4] / MiB if out["max_commit_mib"] is None else max(out["max_commit_mib"], v[4] / MiB)
    return out


KEEP = re.compile(r"copied \d+ MiB|cannot map|failed to map|MoE cache size|lookups|model buffer size|n_past|cache_n|"
                  r"prompt cache|exceeds cache size|restored context checkpoint|forcing full|offloaded", re.I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--cache", type = Path, default = None)
    ap.add_argument("--turns", type = int, default = 8)
    ap.add_argument("--tok", type = int, default = 4000)
    ap.add_argument("--max-tokens", type = int, default = 200)
    ap.add_argument("--vram-free-mib", type = int, default = 16112)
    ap.add_argument("--host-avail-mib", type = int, default = 22000)
    a = ap.parse_args()
    arm = ARMS["base" if a.state.startswith("base") else "head"]
    cache = a.cache or Path(os.environ.get("RUNNER_TEMP") or a.out.parent) / "i22854_cache"
    cache.mkdir(parents = True, exist_ok = True)
    work = a.out.parent / f"i22854_{a.state}"; work.mkdir(parents = True, exist_ok = True)
    res: dict = {"state": a.state, "arm": arm["label"], "os": os.name, "turns": [], "notes": []}
    procs = []
    try:
        t0 = time.time()
        bd = bundle_dir(cache)
        model = cache / SHARDS[0]
        for s in SHARDS:
            fetch(HF + s, cache / s)
        res["setup_s"] = round(time.time() - t0, 1)
        res["sys_before"] = sysmem()
        # No VRAM ballast: on this UMA iGPU an 84 GB hipMalloc ballast in a second process broke the server's
        # HIP init (cudaMemGetInfo: unspecified launch failure). Instead llama.cpp's own fit leaves all but
        # vram_free_mib of the device unused (--fit-target), which gives the same expert split as a 16 GB card.
        q = subprocess.run([sys.executable, "-c", HIP_INFO, str(bd)], capture_output = True, text = True, timeout = 300)
        res["hip_info"] = (q.stdout + q.stderr)[-400:]
        mt = re.search(r"free=(\d+) total=(\d+)", q.stdout)
        dev_total = int(mt.group(2)) if mt else 0
        res["device_total_mib"] = dev_total
        fit_target = max(992, dev_total - a.vram_free_mib + 992) if dev_total else 992
        res["fit_target"] = fit_target
        shared = dev_total > 0.5 * res["sys_before"]["total_mib"]
        res["device_memory_from_ram"] = shared
        res["vram_ballast"] = "READY (fit-target %d, no ballast process)" % fit_target
        # on UMA the model's device share also comes out of RAM: give it back so host pressure matches a dGPU box
        tgt = a.host_avail_mib + (a.vram_free_mib if shared else 0)
        hb, htxt = start_helper(BALLAST_HOST, [tgt], work / "ballast_host.log")
        res["host_ballast"] = htxt[-300:]; res["host_target_avail_mib"] = tgt
        if hb: procs.append(hb)
        res["sys_after_host_ballast"] = sysmem()
        exe = bd / ("llama-server.exe" if WIN else "llama-server")
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        common = list(COMMON); common[common.index("--fit-target") + 1] = str(fit_target)
        cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), *common, *arm["args"]]
        env = dict(os.environ); env.pop("LLAMA_MOE_CACHE_MATERIALIZE", None); env.update(arm["env"])
        if not WIN:
            env["LD_LIBRARY_PATH"] = f"{bd}:{env.get('LD_LIBRARY_PATH', '')}"
        res["cmd"] = cmd[3:]; res["env"] = arm["env"]
        logp = work / "server.log"; lf = open(logp, "w", encoding = "utf-8")
        csvp = work / "typeperf.csv"; tp = typeperf_start(csvp)
        if tp: procs.append(tp)
        t0 = time.time(); srv = subprocess.Popen(cmd, env = env, stdout = lf, stderr = subprocess.STDOUT, cwd = str(bd)); procs.append(srv)
        ok = False
        while time.time() - t0 < 2400 and srv.poll() is None:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout = 5).read(); ok = True; break
            except Exception:
                time.sleep(3)
        res["load_s"] = round(time.time() - t0, 1); res["ready"] = ok
        res["after_load"] = {"proc": procmem(srv.pid), "sys": sysmem()}
        if not ok:
            res["rc"] = srv.poll(); return 0
        msgs = [{"role": "system", "content": "You are a helpful assistant."}]
        for t in range(1, a.turns + 1):
            msgs.append({"role": "user", "content": f"Here is part {t} of a document about {TOPICS[t % 8]}:\n\n{doc(a.tok, 100 + t)}\n\nIn two sentences, what is new in this part?"})
            off = logp.stat().st_size; pm0 = procmem(srv.pid); w0 = time.time()
            j = post(port, {"messages": msgs, "max_tokens": a.max_tokens, "temperature": 0, "top_k": 1, "stream": False})
            w1 = time.time(); tm = j.get("timings", {}); m = j["choices"][0]["message"]
            rep = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                rep["reasoning_content"] = m["reasoning_content"]
            msgs.append(rep)
            pm1 = procmem(srv.pid)
            time.sleep(1.5)
            lines = [l.rstrip()[:240] for l in logp.read_text(encoding = "utf-8", errors = "replace")[off:].splitlines() if KEEP.search(l)]
            res["turns"].append({"turn": t, "wall": round(w1 - w0, 2), "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"),
                                 "prompt_ms": tm.get("prompt_ms"), "tg_n": tm.get("predicted_n"), "tg_tps": tm.get("predicted_per_second"),
                                 "ctx_tokens": (j.get("usage") or {}).get("prompt_tokens"),
                                 "proc": pm1, "faults_delta": (pm1.get("faults", 0) - pm0.get("faults", 0)) if WIN else None,
                                 "sys": sysmem(), "perf": typeperf_window(csvp, w0, w1), "log": lines[-25:]})
            if t == 1:
                w0 = time.time()
                sj = post(port, {"messages": [{"role": "user", "content": "Generate a short title (max 6 words) for: question about canals"}],
                                 "max_tokens": 24, "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}})
                res["side"] = {"wall": round(time.time() - w0, 2), "prompt_n": sj.get("timings", {}).get("prompt_n")}
            a.out.write_text(json.dumps(res, indent = 1), encoding = "utf-8")
        res["end"] = {"proc": procmem(srv.pid), "sys": sysmem()}
        full = logp.read_text(encoding = "utf-8", errors = "replace")
        res["load_log"] = [l.rstrip()[:240] for l in full.splitlines()[:4000] if re.search(r"copied \d+ MiB|cannot map|failed to map|MoE cache size|lookups|model buffer size|offloaded|ggml_cuda_init|Device 0", l)][:40]
    except Exception as e:
        res["error"] = repr(e)
    finally:
        for p in reversed(procs):
            try:
                p.terminate(); p.wait(30)
            except Exception:
                try: p.kill()
                except Exception: pass
        a.out.write_text(json.dumps(res, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
