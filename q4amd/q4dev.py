#!/usr/bin/env python3
"""q4dev: Qwen4-35B-A3B device harness (stdlib only, Python >= 3.9, Windows / macOS / Linux).

usage: python q4dev.py PLAN.json [--only REGEX] [--out DIR]
Each plan entry: {"name", "bin", "args": [...], "test": crash|session|speed|load|probe, "env": {...}, "opts": {...}}
Placeholders in args: {M} = Q4D_MODELS dir, {BIN_<x>} not needed (bin is a key into Q4D_BINS json map: name -> dir).
Env: Q4D_BINS (json file mapping bin name -> directory holding llama-server[.exe]), Q4D_MODELS (model dir),
     Q4D_TEXT (plain text file for long prompts), Q4D_LOAD_S (load timeout, default 1800),
     Q4D_COMMIT_CAP_GB (Windows: job-object commit cap for the server process; optional).
Every result is one JSON line in OUT/res.jsonl and one 'Q4D ...' summary line on stdout.
"""
import base64, http.client, json, os, platform, re, socket, struct, subprocess, sys, threading, time, zlib, random

IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"
OUT = "out"
PORT = int(os.environ.get("Q4D_PORT", "18431"))


def now():
    return time.strftime("%H:%M:%S")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def emit(row):
    with open(os.path.join(OUT, "res.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- system stats
if IS_WIN:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]

    class MSX(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE


def proc_mem(pid):
    """RSS / private / page faults of one process (MiB, count)."""
    try:
        if IS_WIN:
            h = _k32.OpenProcess(0x1000 | 0x0010, False, pid)
            if not h:
                return {}
            c = PMC(); c.cb = ctypes.sizeof(PMC)
            ok = _psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
            _k32.CloseHandle(h)
            if not ok:
                return {}
            return {"rss_mib": c.WorkingSetSize >> 20, "peak_rss_mib": c.PeakWorkingSetSize >> 20,
                    "private_mib": c.PrivateUsage >> 20, "pf": c.PageFaultCount}
        out = subprocess.run(["ps", "-o", "rss=,vsz=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
        r = {"rss_mib": int(out[0]) >> 10} if out else {}
        if IS_MAC:
            t = subprocess.run(["top", "-l", "1", "-pid", str(pid), "-stats", "pid,faults,pageins,mem"],
                               capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            if t:
                p = t[-1].split()
                if len(p) >= 3 and p[0] == str(pid):
                    r["pf"] = p[1]; r["pageins"] = p[2]; r["mem"] = p[3] if len(p) > 3 else None
        else:
            with open(f"/proc/{pid}/stat") as f:
                s = f.read().rsplit(")", 1)[1].split()
            r["pf"] = int(s[7]) + int(s[9]); r["majflt"] = int(s[9])
        return r
    except Exception as e:  # stats must never kill a run
        return {"err": str(e)[:80]}


def sys_mem():
    r = {}
    try:
        if IS_WIN:
            m = MSX(); m.dwLength = ctypes.sizeof(MSX); _k32.GlobalMemoryStatusEx(ctypes.byref(m))
            r = {"avail_mib": m.ullAvailPhys >> 20, "commit_total_mib": (m.ullTotalPageFile - m.ullAvailPageFile) >> 20,
                 "commit_limit_mib": m.ullTotalPageFile >> 20}
        elif IS_MAC:
            v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
            pg = 16384
            mm = re.search(r"page size of (\d+)", v)
            if mm:
                pg = int(mm.group(1))
            for k, key in (("Pages free", "free"), ("Pages active", "active"), ("Pages wired down", "wired"),
                           ("Pages occupied by compressor", "compressed"), ("File-backed pages", "file_backed"),
                           ("Pageins", "pageins"), ("Pageouts", "pageouts"), ("Swapins", "swapins")):
                mm = re.search(k + r":\s+(\d+)", v)
                if mm:
                    n = int(mm.group(1))
                    r[key] = n if key in ("pageins", "pageouts", "swapins") else (n * pg) >> 20
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    if k in ("MemAvailable", "Cached"):
                        r[k] = int(v.split()[0]) >> 10
    except Exception as e:
        r["err"] = str(e)[:80]
    return r


WIN_COUNTERS = [r"\Memory\Standby Cache Normal Priority Bytes", r"\Memory\Standby Cache Reserve Bytes",
                r"\Memory\Standby Cache Core Bytes", r"\Memory\Modified Page List Bytes", r"\Memory\Free & Zero Page List Bytes",
                r"\Memory\Page Faults/sec", r"\Memory\Pages Input/sec", r"\Memory\Committed Bytes",
                r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Adapter Memory(*)\Shared Usage",
                r"\GPU Process Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Shared Usage"]


def win_counters(pid):
    """Standby list, page faults, GPU dedicated / shared memory (system and of this pid) via typeperf."""
    if not IS_WIN:
        return {}
    try:
        p = subprocess.run(["typeperf", "-sc", "1"] + WIN_COUNTERS, capture_output=True, text=True, timeout=60)
        lines = [l for l in p.stdout.splitlines() if l.startswith('"')]
        if len(lines) < 2:
            return {"typeperf": "no data"}
        import csv
        h = next(csv.reader([lines[0]])); v = next(csv.reader([lines[-1]]))
        r = {}
        for name, val in zip(h[1:], v[1:]):
            try:
                x = float(val)
            except ValueError:
                continue
            short = name.split("\\")[-1]
            if "GPU Process Memory" in name:
                if f"pid_{pid}_" not in name:
                    continue
                key = "proc_gpu_" + ("ded" if "Dedicated" in short else "shared")
            elif "GPU Adapter Memory" in name:
                key = "adapter_gpu_" + ("ded" if "Dedicated" in short else "shared")
            else:
                key = re.sub(r"[^a-z0-9]+", "_", short.lower()).strip("_")
            if key.endswith("bytes") or key.startswith(("proc_gpu", "adapter_gpu")):
                x = x / 1048576.0
                key = key.replace("_bytes", "_mib") if key.endswith("bytes") else key + "_mib"
            r[key] = round(r.get(key, 0) + x, 1)
        return r
    except Exception as e:
        return {"typeperf_err": str(e)[:80]}


def nvsmi():
    try:
        q = "memory.used,memory.total,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,clocks_throttle_reasons.active"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        if not out:
            return {}
        p = [x.strip() for x in out[0].split(",")]
        return dict(zip(["gpu_used_mib", "gpu_total_mib", "sm_mhz", "mem_mhz", "temp_c", "power_w", "pstate", "throttle"], p))
    except Exception:
        return {}


def snapshot(pid, full=True):
    r = {"t": now()}
    if pid:
        r.update(proc_mem(pid))
    r.update(sys_mem())
    if full:
        r.update(nvsmi())
        r.update(win_counters(pid))
    return r


# ---------------------------------------------------------------- server
class JobCap:
    """Windows job object with a per-process commit cap (no admin needed)."""

    def __init__(self, gb):
        self.h = None
        if not IS_WIN or not gb:
            return

        class IOC(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("r1", "r2", "r3", "w1", "w2", "w3")]

        class BLI(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class ELI(ctypes.Structure):
            _fields_ = [("Basic", BLI), ("Io", IOC), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        _k32.CreateJobObjectW.restype = wintypes.HANDLE
        self.h = _k32.CreateJobObjectW(None, None)
        e = ELI()
        e.Basic.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        e.ProcessMemoryLimit = int(float(gb) * (1 << 30))
        ok = _k32.SetInformationJobObject(self.h, 9, ctypes.byref(e), ctypes.sizeof(e))
        log(f"Q4D jobcap commit cap {gb} GB set ok={bool(ok)} err={ctypes.get_last_error()}")

    def add(self, pid):
        if not self.h:
            return
        hp = _k32.OpenProcess(0x1F0FFF, False, pid)
        ok = _k32.AssignProcessToJobObject(self.h, hp)
        log(f"Q4D jobcap assign pid {pid} ok={bool(ok)} err={ctypes.get_last_error()}")
        _k32.CloseHandle(hp)


class Server:
    def __init__(self, name, bindir, args, env=None, logname=None):
        self.name = name
        exe = os.path.join(bindir, "llama-server.exe" if IS_WIN else "llama-server")
        self.cmd = [exe] + args + ["--host", "127.0.0.1", "--port", str(PORT)]
        e = dict(os.environ)
        if IS_WIN:
            e["PATH"] = bindir + os.pathsep + e.get("PATH", "")
        elif IS_MAC:
            e["DYLD_LIBRARY_PATH"] = bindir + os.pathsep + e.get("DYLD_LIBRARY_PATH", "")
        else:
            e["LD_LIBRARY_PATH"] = bindir + os.pathsep + e.get("LD_LIBRARY_PATH", "")
        e.update({k: str(v) for k, v in (env or {}).items()})
        self.logpath = os.path.join(OUT, f"srvlog_{logname or name}.txt")
        self.logf = open(self.logpath, "a", encoding="utf-8", errors="replace")
        self.logf.write(f"### {now()} cmd: {' '.join(self.cmd)}\n### env: {json.dumps(env or {})}\n")
        self.logf.flush()
        kw = {"creationflags": 0x00000200} if IS_WIN else {"start_new_session": True}
        self.t0 = time.time()
        self.p = subprocess.Popen(self.cmd, stdout=self.logf, stderr=subprocess.STDOUT, env=e, **kw)
        self.pid = self.p.pid
        cap = os.environ.get("Q4D_COMMIT_CAP_GB") or (env or {}).get("Q4D_COMMIT_CAP_GB")
        self.job = None
        if cap:
            try:
                self.job = JobCap(cap); self.job.add(self.pid)
            except Exception as ex:
                log(f"Q4D jobcap failed: {ex}")
        self.ok = False
        self.peak = {}
        lim = float(os.environ.get("Q4D_LOAD_S", "1800"))
        last_full = 0
        while time.time() - self.t0 < lim:
            if self.p.poll() is not None:
                break
            s = snapshot(self.pid, full=(time.time() - last_full > 5))
            if time.time() - last_full > 5:
                last_full = time.time()
            for k, v in s.items():
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if k in ("avail_mib", "free"):
                    self.peak["min_" + k] = min(self.peak.get("min_" + k, fv), fv)
                else:
                    self.peak["max_" + k] = max(self.peak.get("max_" + k, fv), fv)
            try:
                st, _ = req("GET", "/health", timeout=5)
                if st == 200:
                    self.ok = True
                    break
            except Exception:
                pass
            time.sleep(1)
        self.load_s = round(time.time() - self.t0, 1)

    def alive(self):
        return self.p.poll() is None

    def tail(self, n=40, pat=None):
        try:
            self.logf.flush()
        except ValueError:
            pass
        try:
            with open(self.logpath, encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        except Exception:
            return []
        if pat:
            lines = [l for l in lines if re.search(pat, l, re.I)]
        return lines[-n:]

    def stop(self):
        if self.p.poll() is None:
            try:
                if IS_WIN:
                    subprocess.run(["taskkill", "/PID", str(self.pid), "/T", "/F"], capture_output=True)
                else:
                    self.p.terminate()
                self.p.wait(60)
            except Exception:
                self.p.kill()
        self.logf.close()
        time.sleep(3)


def req(method, path, body=None, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request(method, path, body=json.dumps(body) if body is not None else None,
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def stream_chat(body, timeout=1800):
    """Streams /v1/chat/completions; returns (timings, n_chunks, ttft_s, decode_wall_s, text_len, finish, err)."""
    body = dict(body, stream=True)
    t0 = time.time(); t_first = t_last = None; n = 0; tim = {}; finish = None; tl = 0; parts = []
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            return {"err": f"http {r.status}: {r.read()[:300]!r}"}
        buf = b""
        while True:
            line = r.fp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            try:
                j = json.loads(d)
            except ValueError:
                continue
            if "timings" in j:
                tim = j["timings"]
            for ch in j.get("choices", []):
                de = ch.get("delta", {}) or {}
                parts.append(de.get("content") or "")
                piece = (de.get("content") or "") + (de.get("reasoning_content") or "")
                if piece:
                    n += 1; tl += len(piece)
                    t = time.time()
                    t_first = t_first or t
                    t_last = t
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        res = {"timings": tim, "chunks": n, "text_len": tl, "content": "".join(parts), "finish": finish, "wall_s": round(time.time() - t0, 2)}
        if t_first:
            res["ttft_s"] = round(t_first - t0, 3)
            res["decode_wall_s"] = round((t_last or t_first) - t_first, 3)
        return res
    except Exception as e:
        return {"err": f"{type(e).__name__}: {str(e)[:200]}", "chunks": n, "wall_s": round(time.time() - t0, 2)}
    finally:
        c.close()


# ---------------------------------------------------------------- content
def make_png(seed, w=448, h=448):
    rnd = random.Random(seed)
    img = bytearray()
    shapes = [(rnd.randrange(w), rnd.randrange(h), rnd.randrange(30, 160), (rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)))
              for _ in range(8)]
    for y in range(h):
        img.append(0)
        for x in range(w):
            col = ((x * 255) // w, (y * 255) // h, 128)
            for (cx, cy, r, c) in shapes:
                if (x - cx) ** 2 + (y - cy) ** 2 < r * r:
                    col = c
            img += bytes(col)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(bytes(img), 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


_TEXT = None


def text(nchars, off=0):
    global _TEXT
    if _TEXT is None:
        p = os.environ.get("Q4D_TEXT")
        _TEXT = open(p, encoding="utf-8", errors="replace").read() if p and os.path.exists(p) else \
            ("The history of computing spans abacus, mechanical calculators, vacuum tubes, transistors and chips. " * 4000)
    off = off % max(1, len(_TEXT) - nchars - 1)
    return _TEXT[off:off + nchars]


TOPICS = ["Explain how a transformer language model works, with equations.", "Write a detailed Python implementation of a B-tree with insert and delete, then explain it.",
          "Compare TCP congestion control algorithms in depth.", "Write a short story of about 800 words about a lighthouse keeper.",
          "Derive the closed form of the Fibonacci numbers and prove it.", "Plan a 10 day trip through Japan with a budget table.",
          "Explain how garbage collectors in Java differ, with trade-offs.", "Write a SQL schema and queries for a library system.",
          "Explain quantum entanglement to a high school student, then to a physics graduate.", "Refactor this idea into a Rust CLI: a todo app with tags, and show the code.",
          "Summarise the causes of the 2008 financial crisis.", "Write unit tests in pytest for a function that parses ISO dates.",
          "Describe the CUDA memory hierarchy and how to optimise a matrix multiply.", "Give a detailed recipe for sourdough bread with a schedule.",
          "Explain the proof idea of Godel's incompleteness theorem."]


# ---------------------------------------------------------------- tests
def t_crash(srv_factory, L):
    """~N requests (image captions json, long generations, 8k prompts); restarts the server after a crash."""
    o = L.get("opts", {})
    N = int(o.get("n", 30)); par = int(o.get("par", 1)); maxtok = int(o.get("max_tokens", 3000)); cap_s = float(o.get("cap_s", 1800))
    kinds = o.get("kinds", ["image", "long", "prompt8k"])
    srv = srv_factory(0)
    if not srv.ok:
        return {"load_ok": False, "tail": srv.tail(25)}
    reqs = []
    for i in range(N):
        k = kinds[i % len(kinds)]
        if k == "image":
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": make_png(i)}},
                                                 {"type": "text", "text": "Describe this image in exhaustive detail as JSON with keys objects, colors, layout, story. Then continue the story for a long time."}]}]
            body = {"messages": msgs, "max_tokens": maxtok, "temperature": 0.9, "response_format": {"type": "json_object"}}
        elif k == "long":
            body = {"messages": [{"role": "user", "content": TOPICS[i % len(TOPICS)] + " Be very thorough and long."}],
                    "max_tokens": maxtok, "temperature": 0.9}
        else:
            body = {"messages": [{"role": "user", "content": text(int(o.get("p_chars", 32000)), i * 7919) + "\n\nSummarise the text above in detail."}],
                    "max_tokens": 256, "temperature": 0}
        reqs.append((i, k, body))
    rows = []; crashes = 0; restarts = 0; t0 = time.time(); idx = 0
    lock = threading.Lock()

    def run_one(i, k, body):
        r = stream_chat(body, timeout=900)
        tim = r.get("timings", {})
        row = {"i": i, "kind": k, "ok": "err" not in r, "err": r.get("err"), "n": tim.get("predicted_n"),
               "tg": tim.get("predicted_per_second"), "draft_n": tim.get("draft_n"), "draft_acc": tim.get("draft_n_accepted"),
               "finish": r.get("finish"), "wall": r.get("wall_s")}
        with lock:
            rows.append(row)

    while idx < len(reqs) and time.time() - t0 < cap_s:
        batch = reqs[idx:idx + par]; idx += par
        th = [threading.Thread(target=run_one, args=b) for b in batch]
        [t.start() for t in th]; [t.join() for t in th]
        if not srv.alive() or any(not r["ok"] for r in rows[-len(batch):]):
            time.sleep(2)
            dead = not srv.alive()
            rc = srv.p.poll()
            if dead:
                crashes += 1
                tail = srv.tail(30, r"error|cuda|assert|abort|exception|illegal|fault|failed|GGML")
                log(f"Q4D crash {L['name']} after req {batch[-1][0]} rc={rc}")
                for l in tail[-12:]:
                    log("   ", l[:300])
                emit({"name": L["name"], "event": "crash", "after": [b[0] for b in batch], "kinds": [b[1] for b in batch], "rc": rc, "tail": tail})
                srv.stop(); restarts += 1
                srv = srv_factory(restarts)
                if not srv.ok:
                    break
    srv.stop()
    okn = sum(1 for r in rows if r["ok"])
    tgs = sorted(r["tg"] for r in rows if r["ok"] and r["tg"])
    acc = [r["draft_acc"] / r["draft_n"] for r in rows if r.get("draft_n")]
    return {"requests": len(rows), "ok": okn, "crashes": crashes, "failed_kinds": [r["kind"] for r in rows if not r["ok"]],
            "tg_med": tgs[len(tgs) // 2] if tgs else None, "accept": round(sum(acc) / len(acc), 3) if acc else None,
            "tokens": sum(r["n"] or 0 for r in rows), "elapsed_s": round(time.time() - t0), "rows": rows}


def probe(tag):
    """Fixed short decode probe in a fresh conversation (no cache reuse)."""
    body = {"messages": [{"role": "user", "content": "Count from 1 to 200 in words, separated by commas."}],
            "max_tokens": 256, "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    r = stream_chat(body)
    tim = r.get("timings", {})
    return {"probe": tag, "tg": tim.get("predicted_per_second"), "n": tim.get("predicted_n"), "err": r.get("err")}


def pressure_start(gb):
    """A second process holding gb GiB of VRAM (a browser / game stand-in), via Q4D_TORCH_PY (python with CUDA torch)."""
    py = os.environ.get("Q4D_TORCH_PY")
    if not py:
        log("Q4D pressure skipped: Q4D_TORCH_PY not set"); return None
    flag = os.path.join(os.path.abspath(OUT), "pressure.flag")
    if os.path.exists(flag):
        os.remove(flag)
    code = ("import torch,time,sys;x=torch.empty(int(%f*2**30),dtype=torch.uint8,device='cuda');x.fill_(1);"
            "torch.cuda.synchronize();open(sys.argv[1],'w').write('ok');time.sleep(7200)" % gb)
    p = subprocess.Popen([py, "-c", code, flag], stdout=subprocess.DEVNULL, stderr=open(os.path.join(OUT, "pressure_err.txt"), "a"))
    t0 = time.time()
    while time.time() - t0 < 120 and not os.path.exists(flag) and p.poll() is None:
        time.sleep(1)
    log(f"Q4D pressure {gb} GiB pid {p.pid} up={os.path.exists(flag)} rc={p.poll()} gpu {nvsmi().get('gpu_used_mib')}")
    return p


def pressure_stop(p):
    if p and p.poll() is None:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/F"], capture_output=True)
        else:
            p.kill()
        p.wait(60)
    log(f"Q4D pressure released gpu {nvsmi().get('gpu_used_mib')}")


_CKPT_RE = re.compile(r"created context checkpoint (\d+) of (\d+) .*size = ([0-9.]+) MiB")


def log_stats(srv):
    """Counters from the server log written since the previous call: context checkpoints, draft restores, warnings / errors."""
    try:
        srv.logf.flush()
    except ValueError:
        pass
    off = getattr(srv, "_log_off", 0)
    try:
        with open(srv.logpath, "rb") as f:
            f.seek(off)
            data = f.read()
            srv._log_off = off + len(data)
    except Exception:
        return {}
    txt = data.decode("utf-8", "replace")
    ck = _CKPT_RE.findall(txt)
    r = {"log_kb": round(srv._log_off / 1024), "ckpt_created": len(ck),
         "ckpt_restore": txt.count("(restore checkpoint)"), "ckpt_erase_old": txt.count("erasing old context checkpoint"),
         "graph_lines": len(re.findall(r"graph", txt, re.I)),
         "warn_err": [l[:240] for l in txt.splitlines() if re.search(r"^\S* ?[WE] |error|fail|abort|fallback|disabl", l)][-6:]}
    if ck:
        r["ckpt_last"] = "%s/%s %s MiB" % ck[-1]
    return r


def t_session(srv_factory, L):
    """15 Desktop-style chat turns (images on turns 3, 8, 13), per-turn speed + memory; then restart and repeat."""
    o = L.get("opts", {})
    turns = int(o.get("turns", 15)); reps = int(o.get("sessions", 2)); maxtok = int(o.get("max_tokens", 1500))
    out = {"sessions": []}
    for s in range(reps):
        srv = srv_factory(s)
        if not srv.ok:
            out["sessions"].append({"load_ok": False, "tail": srv.tail(25)}); continue
        sess = {"load_s": srv.load_s, "load_peak": srv.peak, "after_load": snapshot(srv.pid), "probes": [probe("start")], "turns": []}
        hist = []
        press = None
        for t in range(turns):
            if o.get("pressure_gb") and t + 1 == int(o.get("pressure_on", 6)):
                press = pressure_start(float(o["pressure_gb"]))
                sess["pressure_on_turn"] = t + 1
            if press and t + 1 == int(o.get("pressure_off", 11)):
                pressure_stop(press); press = None
                sess["pressure_off_turn"] = t + 1
            content = TOPICS[(t + 5 * s) % len(TOPICS)]
            if t in (2, 7, 12):
                content = [{"type": "image_url", "image_url": {"url": make_png(100 * s + t)}},
                           {"type": "text", "text": "What is in this picture? Then: " + content}]
            hist.append({"role": "user", "content": content})
            r = stream_chat({"messages": hist, "max_tokens": maxtok, "temperature": 0.7, "top_p": 0.95, "top_k": 20})
            tim = r.get("timings", {})
            st = snapshot(srv.pid)
            st.update(log_stats(srv))
            real = None
            if r.get("decode_wall_s") and tim.get("predicted_n"):
                real = round((tim["predicted_n"] - 1) / max(1e-3, r["decode_wall_s"]), 1)
            row = {"turn": t + 1, "err": r.get("err"), "prompt_n": tim.get("prompt_n"), "pp": tim.get("prompt_per_second"),
                   "n": tim.get("predicted_n"), "tg": tim.get("predicted_per_second"), "tg_wall": real,
                   "accept": round(tim["draft_n_accepted"] / tim["draft_n"], 3) if tim.get("draft_n") else None,
                   "ttft": r.get("ttft_s"), "stats": st}
            sess["turns"].append(row)
            log(f"Q4D turn {L['name']} s{s} t{t + 1:02d} prompt {row['prompt_n']} pp {row['pp'] and round(row['pp'])} "
                f"tg {row['tg'] and round(row['tg'], 1)} tg_wall {real} acc {row['accept']} rss {st.get('rss_mib')} "
                f"priv {st.get('private_mib')} pf {st.get('pf')} gpu {st.get('gpu_used_mib')} ded {st.get('proc_gpu_ded_mib')} "
                f"shared {st.get('proc_gpu_shared_mib')} standby {st.get('standby_cache_normal_priority_mib')} avail {st.get('avail_mib')} "
                f"ckpt +{st.get('ckpt_created')} last {st.get('ckpt_last')} restores {st.get('ckpt_restore')} log_kb {st.get('log_kb')} err {row['err']}")
            if t + 1 in [int(x) for x in o.get("probe_at", [])] and srv.alive():
                sess["probes"].append(probe("after_t%d" % (t + 1)))
            if r.get("err") or not srv.alive():
                sess["died"] = {"turn": t + 1, "tail": srv.tail(30, r"error|cuda|assert|abort|illegal|fault|failed")}
                break
            hist.append({"role": "assistant", "content": r.get("content") or "(no answer)"})
        if press:
            pressure_stop(press)
        if srv.alive():
            sess["probes"].append(probe("end"))
        log(f"Q4D probes {L['name']} s{s} " + " ".join(f"{p['probe']}={p['tg'] and round(p['tg'], 1)}" for p in sess["probes"]))
        srv.stop()
        out["sessions"].append(sess)
        tg = [t["tg"] for t in sess["turns"] if t.get("tg")]
        tw = [t["tg_wall"] for t in sess["turns"] if t.get("tg_wall")]
        out.setdefault("summary", []).append({"s": s, "turns": len(sess["turns"]), "tg_first3": tg[:3], "tg_last3": tg[-3:],
                                              "tg_wall_first3": tw[:3], "tg_wall_last3": tw[-3:],
                                              "probes": [(p["probe"], p["tg"]) for p in sess["probes"]], "died": sess.get("died", {}).get("turn")})
    return out


def t_speed(srv_factory, L):
    """pp at ~4k / 16k tokens and tg (256, temp 0, ignore_eos) on 3 prompts; vm/page-fault deltas."""
    o = L.get("opts", {})
    srv = srv_factory(0)
    if not srv.ok:
        return {"load_ok": False, "tail": srv.tail(25)}
    res = {"load_s": srv.load_s, "load_peak": srv.peak, "after_load": snapshot(srv.pid)}
    s0 = snapshot(srv.pid, full=False)
    tg = []; acc = []
    for i, q in enumerate(["Write a long essay about the history of the printing press.",
                           "def quicksort(arr):\n    # Implement and explain quicksort in Python\n",
                           "List one hundred interesting facts about the ocean, numbered."]):
        st, d = req("POST", "/completion", {"prompt": q, "n_predict": int(o.get("n_predict", 256)), "temperature": 0,
                                            "ignore_eos": True, "cache_prompt": False})
        tim = json.loads(d).get("timings", {}) if st == 200 else {}
        tg.append(tim.get("predicted_per_second"))
        if tim.get("draft_n"):
            acc.append(tim["draft_n_accepted"] / tim["draft_n"])
    pp = {}
    for nch in o.get("pp_chars", [16000, 64000]):
        st, d = req("POST", "/completion", {"prompt": text(nch, nch), "n_predict": 64, "temperature": 0, "ignore_eos": True,
                                            "cache_prompt": False})
        tim = json.loads(d).get("timings", {}) if st == 200 else {}
        pp[str(tim.get("prompt_n"))] = {"pp": tim.get("prompt_per_second"), "tg_after": tim.get("predicted_per_second")}
    s1 = snapshot(srv.pid)
    res.update({"tg": tg, "tg_med": sorted(x for x in tg if x)[len([x for x in tg if x]) // 2] if any(tg) else None,
                "accept": round(sum(acc) / len(acc), 3) if acc else None, "pp": pp, "end": s1,
                "delta": {k: (float(s1[k]) - float(s0[k])) for k in ("pf", "pageins", "majflt") if k in s1 and k in s0
                          and str(s1[k]).replace('.', '').isdigit() and str(s0[k]).replace('.', '').isdigit()},
                "alive": srv.alive()})
    if not srv.alive():
        res["tail"] = srv.tail(30, r"error|cuda|assert|abort|illegal|fault|failed")
    res["lines"] = srv.tail(40, r"lazy|load_mode|mlock|mmap|fit|MTP|spec|fus|Metal|offload|buffer size|graph")
    srv.stop()
    return res


def t_load(srv_factory, L):
    """Load only (time, peak commit / RSS, exit status, error lines) plus one text and one image request if it loads."""
    srv = srv_factory(0)
    res = {"load_ok": srv.ok, "load_s": srv.load_s, "load_peak": srv.peak, "rc": srv.p.poll()}
    if srv.ok:
        res["after_load"] = snapshot(srv.pid)
        r1 = stream_chat({"messages": [{"role": "user", "content": "Write a haiku about memory, then explain it."}],
                          "max_tokens": 300, "temperature": 0})
        r2 = stream_chat({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": make_png(7)}},
                                                                    {"type": "text", "text": "Describe the image."}]}],
                          "max_tokens": 200, "temperature": 0})
        r3 = stream_chat({"messages": [{"role": "user", "content": text(int(L.get("opts", {}).get("p_chars", 32000)), 99) + "\n\nSummarise."}], "max_tokens": 128, "temperature": 0})
        res["text"] = {k: r1.get(k) for k in ("err", "finish")} | {"tg": r1.get("timings", {}).get("predicted_per_second")}
        res["image"] = {k: r2.get(k) for k in ("err", "finish")} | {"tg": r2.get("timings", {}).get("predicted_per_second")}
        res["p8k"] = {k: r3.get(k) for k in ("err", "finish")} | {"pp": r3.get("timings", {}).get("prompt_per_second"),
                                                                   "tg": r3.get("timings", {}).get("predicted_per_second")}
        res["end"] = snapshot(srv.pid)
        res["alive"] = srv.alive()
        res["rc"] = srv.p.poll()
    res["tail"] = srv.tail(40, r"error|cuda|assert|abort|illegal|fault|failed|out of memory|alloc|fit|commit|load_tensors|MTP|lazy|buffer size")
    srv.stop()
    return res


def t_md5(srv_factory, L):
    """Greedy text md5 on 4 prompts (n_predict 128), to compare builds / fusion on-off."""
    import hashlib
    srv = srv_factory(0)
    if not srv.ok:
        return {"load_ok": False, "tail": srv.tail(25)}
    out = []
    for q in ["Explain how a hash map works.", "Write a Python function that merges two sorted lists.",
              "The capital of France is", "Translate to German: The weather is nice today and we go for a walk."]:
        st, d = req("POST", "/completion", {"prompt": q, "n_predict": 128, "temperature": 0, "cache_prompt": False})
        j = json.loads(d) if st == 200 else {}
        c = j.get("content", "")
        out.append(hashlib.md5(c.encode()).hexdigest()[:10])
    res = {"md5": out, "alive": srv.alive()}
    srv.stop()
    res["lines"] = srv.tail(60, r"fusion|fuse|use fusion")
    return res


TESTS = {"md5": t_md5, "crash": t_crash, "session": t_session, "speed": t_speed, "load": t_load}


def subst(args):
    m = os.environ.get("Q4D_MODELS", "models")
    sm = os.environ.get("Q4D_SPEED_MODEL", "")
    return [a.replace("{SM}", sm).replace("{M}", m) for a in args]


def main():
    global OUT
    a = sys.argv[1:]
    plan = json.load(open(a[0], encoding="utf-8"))
    only = a[a.index("--only") + 1] if "--only" in a else ""
    OUT = a[a.index("--out") + 1] if "--out" in a else "out"
    os.makedirs(OUT, exist_ok=True)
    bp = os.environ["Q4D_BINS"]
    if bp.endswith(".txt"):  # binargs.txt: --bin=NAME=DIR lines (AMD CI prep)
        bins = {}
        for l in open(bp, encoding="utf-8"):
            l = l.strip()
            if l.startswith("--bin="):
                k, v = l[len("--bin="):].split("=", 1)
                bins.setdefault(k, v)
    else:
        bins = json.load(open(bp, encoding="utf-8"))
    log(f"Q4D host {platform.platform()} py {platform.python_version()} bins {bins}")
    for L in plan:
        if only and not re.search(only, L["name"]):
            continue
        if L["bin"] not in bins or not os.path.isdir(bins[L["bin"]]):
            log(f"Q4D skip {L['name']}: bin {L['bin']} missing"); emit({"name": L["name"], "skipped": "bin missing"}); continue
        if L.get("args_file"):
            if not os.path.exists(L["args_file"]):
                log(f"Q4D skip {L['name']}: {L['args_file']} missing"); emit({"name": L["name"], "skipped": "args_file missing"}); continue
            L = dict(L, args=json.load(open(L["args_file"], encoding="utf-8")) + L["args"])
        args = subst(L["args"])

        def factory(k, L=L, args=args):
            s = Server(L["name"], bins[L["bin"]], args, L.get("env"), logname=f"{L['name']}" + (f"_{k}" if k else ""))
            log(f"Q4D launch {L['name']}#{k} ok={s.ok} load {s.load_s} s rc={s.p.poll()} peak {json.dumps(s.peak)}")
            if not s.ok:
                for l in s.tail(15):
                    log("   ", l[:300])
            return s
        t0 = time.time()
        try:
            r = TESTS[L["test"]](factory, L)
        except Exception as e:
            import traceback
            r = {"exception": traceback.format_exc()[-1500:]}
        row = {"name": L["name"], "bin": L["bin"], "test": L["test"], "args": args, "env": L.get("env"), "elapsed_s": round(time.time() - t0)}
        row.update(r)
        emit(row)
        brief = {k: r.get(k) for k in ("md5", "summary", "load_ok", "load_s", "requests", "ok", "crashes", "failed_kinds", "tg_med", "accept",
                                       "tokens", "pp", "alive", "rc", "text", "image", "p8k", "delta", "exception") if k in r}
        log(f"Q4D result {L['name']} {json.dumps(brief, default=str)[:900]}")


if __name__ == "__main__":
    main()
