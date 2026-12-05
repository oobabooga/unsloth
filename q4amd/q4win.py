#!/usr/bin/env python3
"""q4win: Windows RAM-pressure A/B for the mmap load of a spilled MoE (stdlib only, Python >= 3.9).

usage:
  python q4win.py run PLAN.json OUT_DIR      run the plan (adaptive hog levels, see below)
  python q4win.py hog --free-gib G           (internal) hold RAM until only G GiB stays available
  python q4win.py summ OUT_DIR               print the summary table again

Plan JSON: {"model": path, "bins": {name: dir}, "path_prepend": [dirs], "common": [args], "arms": [{"name", "bin", "args": [...],
"env": {...}}], "probe_arm": name, "levels": [GiB available after the hog, loose to tight], "rounds": N, "max_tokens": N,
"collapse_ratio": 0.5}

Flow: 1) every arm once without a hog (reference); 2) for each level, start the hog, run the probe arm once; the first level where
the probe's median decode is below collapse_ratio x its reference (or it fails) is the test level; 3) every arm `rounds` times there
(rotated); if no level collapses, the full set runs at the tightest level anyway (the result is then VOID as a fix test).
Per launch: load time, 3 chat requests (decode / prompt tok/s, drafts), process working set (total / private), the working-set
resident MiB of each mapped GGUF view (QueryWorkingSet), system hard-fault page reads (NtQuerySystemInformation PageReadCount) and
soft transition faults per request, available RAM, standby list sizes (typeperf), the server's load-mode / unmap log lines.
"""
import json, os, re, subprocess, sys, threading, time, statistics, http.client

IS_WIN = os.name == "nt"
PORT = int(os.environ.get("Q4W_PORT", "18437"))
GiB = 1 << 30
MiB = 1 << 20

if IS_WIN:
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.GetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    k32.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    k32.VirtualQueryEx.restype = ctypes.c_size_t
    k32.VirtualQueryEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    psapi.QueryWorkingSet.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetMappedFileNameW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    ntdll.NtQuerySystemInformation.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
    ntdll.NtSetSystemInformation.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong]
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p]
    advapi.AdjustTokenPrivileges.argtypes = [wintypes.HANDLE, wintypes.BOOL, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]

    class PMCX2(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t),
                    ("PrivateWorkingSetSize", ctypes.c_size_t), ("SharedCommitUsage", ctypes.c_ulonglong)]

    class MSX(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    class MBI(ctypes.Structure):
        _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p), ("AllocationProtect", wintypes.DWORD),
                    ("PartitionId", wintypes.WORD), ("RegionSize", ctypes.c_size_t), ("State", wintypes.DWORD),
                    ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD)]


def log(*a):
    print("[%s]" % time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------------------------ system stats
def avail_bytes():
    if IS_WIN:
        m = MSX(); m.dwLength = ctypes.sizeof(MSX)
        k32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) * 1024
    return 0


def sysperf():
    """cumulative system page reads from disk (hard faults) and transition (soft) faults; Windows only"""
    if not IS_WIN:
        try:
            v = dict(l.split() for l in open("/proc/vmstat"))
            return {"page_read": int(v.get("pgmajfault", 0)), "transition": int(v.get("pgfault", 0))}
        except Exception:
            return {}
    buf = ctypes.create_string_buffer(1024)
    ret = ctypes.c_ulong(0)
    st = ntdll.NtQuerySystemInformation(2, buf, 1024, ctypes.byref(ret))   # SystemPerformanceInformation
    if st != 0:
        return {"err": "ntqsi 0x%x" % (st & 0xFFFFFFFF)}
    u = lambda off: int.from_bytes(buf.raw[off:off + 4], "little")
    # SYSTEM_PERFORMANCE_INFORMATION: 4 LARGE_INTEGER (32 B), then ULONGs: IoRead/Write/OtherOps (32/36/40), AvailablePages 44,
    # CommittedPages 48, CommitLimit 52, PeakCommitment 56, PageFaultCount 60, CopyOnWrite 64, TransitionCount 68,
    # CacheTransition 72, DemandZero 76, PageReadCount 80, PageReadIoCount 84
    return {"avail_pages_mib": u(44) * 4096 // MiB, "page_faults": u(60), "transition": u(68), "page_read": u(80),
            "page_read_io": u(84)}


def proc_mem(pid):
    if not IS_WIN:
        try:
            r = {}
            for l in open("/proc/%d/status" % pid):
                if l.startswith(("VmRSS", "RssAnon", "RssFile")):
                    k, v = l.split(":"); r[k] = int(v.split()[0]) >> 10
            return {"ws_mib": r.get("VmRSS"), "priv_ws_mib": r.get("RssAnon"), "file_mib": r.get("RssFile")}
        except Exception:
            return {}
    h = k32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        return {}
    try:
        c = PMCX2(); c.cb = ctypes.sizeof(PMCX2)
        if not psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            c = PMCX2(); c.cb = ctypes.sizeof(PMCX2) - 16   # older layout without EX2 fields
            psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
        return {"ws_mib": c.WorkingSetSize // MiB, "peak_ws_mib": c.PeakWorkingSetSize // MiB, "priv_ws_mib": c.PrivateWorkingSetSize // MiB,
                "private_mib": c.PrivateUsage // MiB, "pf": c.PageFaultCount}
    finally:
        k32.CloseHandle(h)


def map_residency(pid):
    """working-set resident MiB of each mapped view whose file name ends in .gguf (Windows: QueryWorkingSet; Linux: n/a)"""
    if not IS_WIN:
        return {}
    h = k32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        return {"err": "open"}
    try:
        views = {}
        addr = 0
        mbi = MBI()
        while k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi)):
            base = mbi.BaseAddress or 0
            size = mbi.RegionSize
            if mbi.Type == 0x40000 and mbi.State == 0x1000:   # MEM_MAPPED, MEM_COMMIT
                ab = mbi.AllocationBase or 0
                v = views.setdefault(ab, [base, base + size])
                v[0] = min(v[0], base); v[1] = max(v[1], base + size)
            addr = base + size
            if size == 0 or addr >= (1 << 47):
                break
        named = {}
        nbuf = ctypes.create_unicode_buffer(1024)
        for ab, (lo, hi) in views.items():
            if hi - lo < 64 * MiB:
                continue
            n = psapi.GetMappedFileNameW(h, ctypes.c_void_p(ab), nbuf, 1024)
            name = nbuf.value[:n] if n else "?"
            if name.lower().endswith(".gguf"):
                named[os.path.basename(name)] = (lo, hi)
        if not named:
            return {"views": 0}
        cap = 1 << 20
        for _ in range(6):
            buf = ctypes.create_string_buffer(8 + 8 * cap)
            if psapi.QueryWorkingSet(h, buf, len(buf)):
                break
            need = int.from_bytes(buf.raw[:8], "little")
            cap = max(cap * 2, need + (1 << 18))
        else:
            return {"err": "qws"}
        import array
        n = int.from_bytes(buf.raw[:8], "little")
        arr = array.array("Q"); arr.frombytes(buf.raw[8:8 + 8 * n])
        out = {}
        for name, (lo, hi) in named.items():
            plo, phi = lo >> 12, hi >> 12
            cnt = 0
            for e in arr:
                p = e >> 12
                if plo <= p < phi:
                    cnt += 1
            out[name] = {"view_mib": (hi - lo) // MiB, "ws_mib": cnt * 4096 // MiB}
        out["ws_entries"] = n
        return out
    except Exception as e:
        return {"err": str(e)[:100]}
    finally:
        k32.CloseHandle(h)


WIN_COUNTERS = [r"\Memory\Standby Cache Normal Priority Bytes", r"\Memory\Standby Cache Reserve Bytes",
                r"\Memory\Standby Cache Core Bytes", r"\Memory\Modified Page List Bytes", r"\Memory\Free & Zero Page List Bytes"]


def counters():
    if not IS_WIN:
        return {}
    try:
        import csv
        p = subprocess.run(["typeperf", "-sc", "1"] + WIN_COUNTERS, capture_output=True, text=True, timeout=60)
        lines = [l for l in p.stdout.splitlines() if l.startswith('"')]
        h = next(csv.reader([lines[0]])); v = next(csv.reader([lines[-1]]))
        r = {}
        for name, val in zip(h[1:], v[1:]):
            key = re.sub(r"[^a-z0-9]+", "_", name.split("\\")[-1].lower()).replace("_bytes", "").strip("_") + "_mib"
            try:
                r[key] = round(float(val) / MiB)
            except ValueError:
                pass
        return r
    except Exception as e:
        return {"typeperf_err": str(e)[:80]}


def purge_standby():
    """best effort (needs admin): empty the standby list so every launch starts with a cold file cache"""
    if not IS_WIN:
        return "n/a"
    try:
        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class TP(ctypes.Structure):
            _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Luid", LUID), ("Attributes", wintypes.DWORD)]
        tok = wintypes.HANDLE()
        advapi.OpenProcessToken(k32.GetCurrentProcess(), 0x0020 | 0x0008, ctypes.byref(tok))
        luid = LUID()
        advapi.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", ctypes.byref(luid))
        tp = TP(1, luid, 2)
        advapi.AdjustTokenPrivileges(tok, False, ctypes.byref(tp), 0, None, None)
        err = ctypes.get_last_error()
        k32.CloseHandle(tok)
        cmd = ctypes.c_int(4)   # MemoryPurgeStandbyList
        st = ntdll.NtSetSystemInformation(80, ctypes.byref(cmd), 4)   # SystemMemoryListInformation
        return "ok" if st == 0 else "fail 0x%x (priv err %d)" % (st & 0xFFFFFFFF, err)
    except Exception as e:
        return "err " + str(e)[:60]


# ------------------------------------------------------------------------------------------------------------------ RAM hog
def hog_main(free_gib, parent):
    CH = 256 * MiB
    target = int(free_gib * GiB)
    held = 0
    mode = "locked"
    blocks = []
    hp = k32.OpenProcess(0x00100000, False, parent) if (IS_WIN and parent) else None   # SYNCHRONIZE
    if IS_WIN:
        cur = k32.GetCurrentProcess()
        mn, mx = ctypes.c_size_t(), ctypes.c_size_t()
        k32.GetProcessWorkingSetSize(cur, ctypes.byref(mn), ctypes.byref(mx))
        base_min = mn.value
    while avail_bytes() > target + CH and held < 200 * GiB:
        if IS_WIN:
            p = k32.VirtualAlloc(None, CH, 0x3000, 0x04)
            if not p:
                break
            ctypes.memset(p, 1, CH)
            if mode == "locked":
                ok = k32.SetProcessWorkingSetSizeEx(cur, base_min + held + CH + 64 * MiB, base_min + held + CH + 512 * MiB, 0)
                if not ok or not k32.VirtualLock(ctypes.c_void_p(p), CH):
                    mode = "touch (lock failed at %.1f GiB, err %d)" % (held / GiB, ctypes.get_last_error())
            blocks.append(p)
        else:
            b = bytearray(CH)
            for i in range(0, CH, 4096):
                b[i] = 1
            blocks.append(b)
            mode = "touch"
        held += CH
    print("HOG_READY " + json.dumps({"held_gib": round(held / GiB, 2), "avail_gib": round(avail_bytes() / GiB, 2), "mode": mode}), flush=True)
    t0 = time.time()
    last = time.time()
    while time.time() - t0 < 5 * 3600:
        time.sleep(5)
        if hp and k32.WaitForSingleObject(hp, 0) == 0:   # parent gone
            break
        if not mode.startswith("locked") and time.time() - last > 30:   # keep the unlocked pages in the working set
            last = time.time()
            for i, p in enumerate(blocks):
                if IS_WIN:
                    ctypes.memset(p, 2 + (i & 1), CH)
                else:
                    for j in range(0, CH, 4096):
                        p[j] = 2
    sys.exit(0)


class Hog:
    def __init__(self, free_gib):
        self.p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "hog", "--free-gib", str(free_gib), "--parent",
                                   str(os.getpid())], stdout=subprocess.PIPE, text=True)
        self.info = None
        t0 = time.time()
        for line in self.p.stdout:
            if line.startswith("HOG_READY"):
                self.info = json.loads(line.split(" ", 1)[1])
                break
        self.info = self.info or {"err": "no HOG_READY"}
        self.info["setup_s"] = round(time.time() - t0, 1)
        log("hog", free_gib, self.info)

    def stop(self):
        try:
            self.p.kill(); self.p.wait(timeout=60)
        except Exception:
            pass
        time.sleep(5)


# ------------------------------------------------------------------------------------------------------------------ server
PROMPTS = [
    "Explain in detail how a hash map handles collisions, with a short Python example.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle. Keep it vivid.",
    ("Summarize the following notes into five bullet points, then suggest a title.\n" +
     " ".join(["The committee met on Tuesday to review the quarterly budget, the new hiring plan, the office move, "
               "and the customer feedback survey; members disagreed about the timeline but agreed on the priorities."] * 8)),
]


def http_json(method, path, body=None, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    try:
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        return r.status, (json.loads(data) if data[:1] in (b"{", b"[") else data.decode("utf-8", "replace"))
    finally:
        c.close()


def run_launch(plan, arm, level, rnd, hog_info, outdir):
    name = arm["name"]
    exe = os.path.join(plan["bins"][arm["bin"]], "llama-server.exe" if IS_WIN else "llama-server")
    args = [exe, "-m", plan["model"], "--port", str(PORT), "--host", "127.0.0.1"] + plan["common"] + arm.get("args", [])
    env = dict(os.environ)
    env.update({k: str(v) for k, v in arm.get("env", {}).items()})
    if plan.get("path_prepend"):
        env["PATH"] = os.pathsep.join(plan["path_prepend"] + [env.get("PATH", "")])
    tag = "%s_%s_r%d" % (level, name, rnd)
    logp = os.path.join(outdir, "srv_%s.log" % tag)
    row = {"level": level, "arm": name, "round": rnd, "hog": hog_info, "purge": purge_standby(), "pre_avail_mib": avail_bytes() // MiB,
           "pre_counters": counters(), "args": args[1:], "env": arm.get("env", {})}
    t0 = time.time()
    with open(logp, "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        ok = False
        while time.time() - t0 < plan.get("load_timeout_s", 900):
            if p.poll() is not None:
                break
            try:
                st, _ = http_json("GET", "/health", timeout=5)
                if st == 200:
                    ok = True
                    break
            except Exception:
                pass
            time.sleep(1)
        row["load_s"] = round(time.time() - t0, 1)
        if not ok:
            row["error"] = "load failed (exit %s)" % p.poll()
            return row
        time.sleep(2)
        row["after_load"] = {"proc": proc_mem(p.pid), "maps": map_residency(p.pid), "avail_mib": avail_bytes() // MiB, "counters": counters()}
        reqs = []
        for i, pr in enumerate(PROMPTS):
            s0 = sysperf(); m0 = proc_mem(p.pid); q0 = time.time()
            body = {"messages": [{"role": "user", "content": pr}], "max_tokens": plan.get("max_tokens", 96), "temperature": 0,
                    "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
            rq = {"i": i}
            try:
                st, resp = http_json("POST", "/v1/chat/completions", body, timeout=plan.get("req_timeout_s", 420))
                tm = resp.get("timings", {}) if isinstance(resp, dict) else {}
                rq.update({"status": st, "tg": tm.get("predicted_per_second"), "pp": tm.get("prompt_per_second"),
                           "n_gen": tm.get("predicted_n"), "n_prompt": tm.get("prompt_n"), "draft_n": tm.get("draft_n"),
                           "draft_acc": tm.get("draft_n_accepted")})
                if st != 200:
                    rq["error"] = str(resp)[:300]
            except Exception as e:
                rq["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
            rq["wall_s"] = round(time.time() - q0, 2)
            s1 = sysperf(); m1 = proc_mem(p.pid)
            for k in ("page_read", "page_read_io", "transition"):
                if k in s0 and k in s1:
                    rq["d_" + k] = s1[k] - s0[k]
            if "pf" in m0 and "pf" in m1:
                rq["d_proc_pf"] = m1["pf"] - m0["pf"]
            rq["ws_mib"] = m1.get("ws_mib"); rq["priv_ws_mib"] = m1.get("priv_ws_mib"); rq["avail_mib"] = avail_bytes() // MiB
            if rq.get("n_gen"):
                rq["hard_pages_per_tok"] = round(rq.get("d_page_read", 0) / rq["n_gen"], 1)
            reqs.append(rq)
            log(tag, "req", i, {k: rq.get(k) for k in ("tg", "pp", "n_gen", "hard_pages_per_tok", "ws_mib", "avail_mib", "error")})
            if "error" in rq:
                break
            if p.poll() is not None:
                rq["error"] = "server exited %s" % p.poll()
                break
        row["requests"] = reqs
        row["end"] = {"proc": proc_mem(p.pid), "maps": map_residency(p.pid), "avail_mib": avail_bytes() // MiB, "counters": counters()}
    finally:
        try:
            p.terminate(); p.wait(timeout=60)
        except Exception:
            p.kill()
        time.sleep(3)
        try:
            txt = open(logp, encoding="utf-8", errors="replace").read()
            row["log_lines"] = [l for l in txt.splitlines() if re.search(
                r"unmapped|load.mode|mmap|VirtualUnlock|lazy|pinned|moe.cache|MoE cache|CUDA0 model buffer|CPU_Mapped|CUDA_Host|error|failed",
                l, re.I)][:60]
            row["log_tail"] = txt.splitlines()[-15:] if "error" in row or any("error" in r for r in row.get("requests", [])) else []
        except Exception:
            pass
    return row


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def row_decode(row):
    rs = row.get("requests") or []
    if not rs or any("error" in r for r in rs):
        return 0.0
    return med([r.get("tg") for r in rs]) or 0.0


# ------------------------------------------------------------------------------------------------------------------ plan
def run(plan_path, outdir):
    raw = open(plan_path, encoding="utf-8").read().replace("{W}", os.environ.get("AMD_CI_WORK", "").replace("\\", "/"))
    plan = json.loads(raw)
    os.makedirs(outdir, exist_ok=True)
    resf = os.path.join(outdir, "rows.jsonl")
    arms = plan["arms"]
    byname = {a["name"]: a for a in arms}
    ratio = plan.get("collapse_ratio", 0.5)
    t_start = time.time()

    def emit(row):
        with open(resf, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log("ROW", row["level"], row["arm"], "r%d" % row["round"], "load_s", row.get("load_s"), "tg", row_decode(row),
            "err", row.get("error") or [r.get("error") for r in row.get("requests", []) if r.get("error")])

    log("system", {"avail_gib": round(avail_bytes() / GiB, 1), "sysperf": sysperf(), "counters": counters(), "purge": purge_standby()})
    ref = {}
    for a in arms:
        r = run_launch(plan, a, "nohog", 0, None, outdir); emit(r); ref[a["name"]] = row_decode(r)
    probe = plan["probe_arm"]
    test_level = None
    levels = plan["levels"]
    if not levels:
        summ(outdir)
        return
    for L in levels:
        hog = Hog(L)
        try:
            r = run_launch(plan, byname[probe], "L%s" % L, 0, hog.info, outdir); emit(r)
            d = row_decode(r)
            log("probe", L, "decode", d, "ref", ref[probe])
            if d < ratio * ref[probe]:
                test_level = L
                break
        finally:
            hog.stop()
    collapsed = test_level is not None
    if not collapsed:
        test_level = levels[-1]
        log("no collapse of the probe at any level: full set at the tightest level", test_level)
    hog = Hog(test_level)
    try:
        for rnd in range(1, plan.get("rounds", 2) + 1):
            order = arms[rnd % len(arms):] + arms[:rnd % len(arms)]
            for a in order:
                r = run_launch(plan, a, "L%s" % test_level, rnd, hog.info, outdir); emit(r)
    finally:
        hog.stop()
    # the fix collapses too at the test level: one round at the midpoint to the previous (looser) level
    idx = levels.index(test_level)
    rows = [json.loads(l) for l in open(resf, encoding="utf-8")]
    head = plan.get("head_arm")
    if collapsed and head and idx > 0 and time.time() - t_start < plan.get("budget_s", 4 * 3600):
        hd = med([row_decode(x) for x in rows if x["level"] == "L%s" % test_level and x["arm"] == head and x["round"] > 0])
        if hd is not None and hd < ratio * ref.get(head, 0):
            mid = round((test_level + levels[idx - 1]) / 2, 1)
            hog = Hog(mid)
            try:
                for a in arms:
                    r = run_launch(plan, a, "L%s" % mid, 1, hog.info, outdir); emit(r)
            finally:
                hog.stop()
    json.dump({"collapsed": collapsed, "test_level": test_level, "ref": ref, "elapsed_s": round(time.time() - t_start)},
              open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8"))
    summ(outdir)


def summ(outdir):
    rows = [json.loads(l) for l in open(os.path.join(outdir, "rows.jsonl"), encoding="utf-8")]
    lines = ["| level | arm | round | load s | decode tok/s (per request) | prompt tok/s | hard pages/token | proc WS / private WS MiB (end) | "
             "gguf1 WS MiB after load / end | gguf2 WS MiB end | avail MiB end | unmap line | error |", "|" + "---|" * 13]
    for r in rows:
        rs = r.get("requests") or []
        maps_l = (r.get("after_load") or {}).get("maps") or {}
        maps_e = (r.get("end") or {}).get("maps") or {}
        g = lambda m, i: [v for k, v in sorted(m.items()) if isinstance(v, dict)][i]["ws_mib"] if len([v for v in m.values() if isinstance(v, dict)]) > i else "-"
        pe = (r.get("end") or {}).get("proc") or {}
        un = [l for l in r.get("log_lines", []) if "unmapped" in l]
        un = re.sub(r".*unmapped", "unmapped", un[0])[:60] if un else "-"
        err = r.get("error") or "; ".join(x.get("error", "") for x in rs if x.get("error"))
        lines.append("| %s | %s | %d | %s | %s | %s | %s | %s / %s | %s / %s | %s | %s | %s | %s |" % (
            r["level"], r["arm"], r["round"], r.get("load_s"), " ".join("%.1f" % (x.get("tg") or 0) for x in rs),
            " ".join("%.0f" % (x.get("pp") or 0) for x in rs), " ".join(str(x.get("hard_pages_per_tok", "-")) for x in rs),
            pe.get("ws_mib", "-"), pe.get("priv_ws_mib", "-"), g(maps_l, 0), g(maps_e, 0), g(maps_e, 1),
            (r.get("end") or {}).get("avail_mib", "-"), un, err[:80]))
    txt = "\n".join(lines)
    open(os.path.join(outdir, "summary.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt, flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "hog":
        fg = float(sys.argv[sys.argv.index("--free-gib") + 1])
        par = int(sys.argv[sys.argv.index("--parent") + 1]) if "--parent" in sys.argv else 0
        hog_main(fg, par)
    elif len(sys.argv) >= 4 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "summ":
        summ(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
