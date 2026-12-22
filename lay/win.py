"""Windows: cold 8K / 32K prompts of Qwen4 with the lookup table read from disk: today, with LLAMA_LAZY_LOOKAHEAD=1, and the table in RAM.
usage: win.py BIN_DIR FIRST_SHARD OUT_DIR ROUNDS [extra llama-server arguments]"""
import ctypes as C, glob, hashlib, json, os, re, socket, statistics as st, subprocess, sys, time, urllib.request
BIN, M, OUT, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); EXTRA = sys.argv[5:]; os.makedirs(OUT, exist_ok=True); PORT = 18741; T0 = time.time()
K = C.WinDLL("kernel32", use_last_error=True); H = C.c_void_p; K.CreateFileW.restype = H; K.CreateFileW.argtypes = [C.c_wchar_p, C.c_uint, C.c_uint, H, C.c_uint, C.c_uint, H]; K.CloseHandle.argtypes = [H]
K.DeviceIoControl.argtypes = [H, C.c_uint, H, C.c_uint, H, C.c_uint, H, H]; K.GetCurrentProcess.restype = H
VOL = K.CreateFileW("\\\\.\\" + os.path.abspath(M)[:2], 0, 3, None, 3, 0, None); FILES = sorted(glob.glob(M.replace("00001-of", "*-of")))
def disk():  # MB read, reads, summed read time in ms, of the whole drive (DISK_PERFORMANCE)
    b = C.create_string_buffer(128); n = C.c_uint(); ok = K.DeviceIoControl(VOL, 0x70020, None, 0, b, 128, C.byref(n), None); q = C.cast(b, C.POINTER(C.c_longlong))
    return (q[0] / 1e6, C.cast(b, C.POINTER(C.c_uint))[10], q[2] / 1e4) if ok else (0, 0, 0)
K.SetConsoleCtrlHandler(None, 0)  # the servers must get Ctrl+C even if this process was started with it ignored
def ram():  # free RAM in GB
    b = (C.c_ulonglong * 8)(); C.cast(b, C.POINTER(C.c_uint))[0] = 64; K.GlobalMemoryStatusEx(b); return round(b[2] / 1e9, 1)
def purge():  # empty the standby list (needs an administrator), and open the files past the cache
    A = C.WinDLL("advapi32"); t = H(); A.OpenProcessToken.argtypes = [H, C.c_uint, H]; A.OpenProcessToken(K.GetCurrentProcess(), 0x28, C.byref(t))
    class TP(C.Structure): _fields_ = [("n", C.c_uint), ("lo", C.c_uint), ("hi", C.c_int), ("a", C.c_uint)]
    l = (C.c_uint * 2)(); A.LookupPrivilegeValueW.argtypes = [H, C.c_wchar_p, H]; A.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", l); p = TP(1, l[0], C.c_int(l[1]).value, 2)
    A.AdjustTokenPrivileges.argtypes = [H, C.c_int, H, C.c_uint, H, H]; A.AdjustTokenPrivileges(t, 0, C.byref(p), 0, None, None); K.CloseHandle(t)
    c = C.c_int(4); r = C.WinDLL("ntdll").NtSetSystemInformation(80, C.byref(c), 4)
    for f in FILES: K.CloseHandle(K.CreateFileW(f, 0x80000000, 3, None, 3, 0x20000000, None))
    return "standby list purged" if r >= 0 else "files opened without cache"
def http(u, b=None, t=1800): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, u), data=json.dumps(b).encode() if b else None, headers={"Content-Type": "application/json"}), timeout=t).read())
L = os.path.dirname(os.__file__); src = "".join(open(f, encoding="utf-8", errors="replace").read() for f in sorted(glob.glob(L + "/*.py")) + sorted(glob.glob(L + "/*/*.py"))); CH = 3.7
ARMS = {"ram": (["--lazy-mode", "off"], {}), "today": (["--lazy-mode", "on"], {}), "patch": (["--lazy-mode", "on"], {"LLAMA_LAZY_LOOKAHEAD": "1"}), "once": (["--lazy-mode", "on"], {}), "both": (["--lazy-mode", "on"], {"LLAMA_LAZY_LOOKAHEAD": "1", "LLAMA_LAZY_READ_ONCE": "1"})}; rows = []
def launch(arm, lf):
    x, e = ARMS[arm]; f = open(lf, "w"); env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_LAZY_")}; env.update(e); env["PATH"] = BIN + os.pathsep + env["PATH"]
    p = subprocess.Popen([os.path.join(BIN, "llama-server.exe"), "-m", M, "-np", "1", "-c", "65536", "-ub", "1024", "--load-mode", "none", "-lv", "4", "--host", "127.0.0.1", "--port", str(PORT)] + x + EXTRA, stdout=f, stderr=subprocess.STDOUT, env=env, creationflags=0x10); t = time.time()  # own console, for Ctrl+C
    while p.poll() is None and time.time() - t < 600:
        try:
            if http("health", t=5)["status"] == "ok": return p, f, round(time.time() - t, 1)
        except Exception: time.sleep(0.5)
    rc = p.poll(); rc is None and p.kill(); raise RuntimeError("no server, exit %s" % rc)
def ctrl_c(p):  # a normal stop: Ctrl+C in the server's own console
    subprocess.run([sys.executable, "-c", "import ctypes,sys,time;k=ctypes.windll.kernel32;k.FreeConsole();a=k.AttachConsole(int(sys.argv[1]));k.SetConsoleCtrlHandler(None,1);b=k.GenerateConsoleCtrlEvent(0,0);time.sleep(0.3);sys.exit(0 if a and b else 1)", str(p.pid)]); t = time.time()
    try: rc = p.wait(90)
    except Exception: p.kill(); p.wait(); rc = "KILLED"
    return rc, round(time.time() - t, 1)
DEC = bool(os.environ.get("WIN_DECODE"))  # only decode speed on new text
SET = [("hello", 0, 0, 4)] + ([("0.5K new %d, decode" % i, 60000 + 900 * i, 500, 384) for i in range(1, 6)] if DEC else [("8K cold 1", 0, 8192, 4), ("8K cold 2", 8192, 8192, 4), ("32K cold", 16384, 32768, 4), ("8K warm", 0, 8192, 4), ("pause, 8K cold 3", 70000, 8192, 4), ("0.5K new, decode", 49152, 500, 384)])
def start(arm, rnd):
    how = purge(); lf = os.path.join(OUT, "%s_%d.log" % (arm, rnd)); r = {"arm": arm, "round": rnd, "how": how, "req": []}; rows.append(r); p = None
    try:
        p, f, r["load_s"] = launch(arm, lf); r["free_gb"] = [ram()]
        if arm == "once":  # the whole table read once after the load
            t = time.time(); h = open(FILES[-1], "rb", buffering=0); n = 0
            while True:
                b = h.read(1 << 23)
                if not b: break
                n += len(b)
            h.close(); r["free_gb"].append(ram()); r["once"] = "%.1f GB in %.1f s" % (n / 1e9, time.time() - t)
        for nm, o, c, n in SET:
            if "pause" in nm: time.sleep(6)
            o = int(rnd * 200000 + o * CH); d0 = disk(); q = http("completion", {"prompt": src[o:o + int(c * CH)] if c else "Hello, who are you?", "n_predict": n, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False, "ignore_eos": True}); d1 = disk(); z = q["timings"]
            r["req"].append({"name": nm, "n": z["prompt_n"], "tps": round(z["prompt_per_second"]), "ms": round(z["prompt_ms"]), "dec": round(z["predicted_per_second"], 1), "MB": round(d1[0] - d0[0]), "reads": d1[1] - d0[1], "qd": round((d1[2] - d0[2]) / max(1, z["prompt_ms"]), 1), "sha": hashlib.sha256(q["content"].encode()).hexdigest()[:10]})
    except Exception as x: r["err"] = repr(x)[:200]
    if p: r["exit"] = ctrl_c(p); f.close()
    t = open(lf, errors="replace").read(); r["ahead"] = re.findall(r"~llama_row_lookahead: (.*)", t); r["prefetch"] = "enabling prefetch" in t; r["whole"] = re.findall(r"read_next: (.*)", t); json.dump(rows, open(os.path.join(OUT, "win.json"), "w"), indent=1)
    print("%5ds %-6s %d | load %s s, free RAM %s GB | exit %s | %s | prefetch %s | ahead %s | %s\n      %s" % (time.time() - T0, arm, rnd, r.get("load_s"), r.get("free_gb"), r.get("exit"), how, r["prefetch"], r["ahead"], r.get("err") or r.get("once") or r["whole"] or "", " | ".join("%s: %d tok %d tok/s, %d MB, %d reads, %s at a time, dec %s" % (q["name"], q["n"], q["tps"], q["MB"], q["reads"], q["qd"], q["dec"]) for q in r["req"])), flush=True)
def leave(o, wait):  # a client that asks for a 50K prompt and goes away
    b = json.dumps({"prompt": src[o:o + 185000], "n_predict": 4, "cache_prompt": False}).encode(); s = socket.create_connection(("127.0.0.1", PORT)); s.sendall(b"POST /completion HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b); time.sleep(wait); return s
print("threads", os.cpu_count(), "text", len(src), "files", FILES, "extra", EXTRA, flush=True); O = ["today", "both", "ram"] if DEC else ["today", "patch", "both", "ram"]; start("today", 9)  # thrown away
for i in range(N):
    for a in (O if i % 2 == 0 else O[::-1]): start(a, i)
R = [r for r in rows if r["round"] != 9]; ok = not any(r.get("err") for r in rows); print("\n%-20s" % "median tok/s" + "".join("%10s" % a for a in O) + "   " + " / ".join(O[1:]) + " against today, per round")
for k, s in enumerate(SET):
    f = "dec" if "decode" in s[0] else "tps"; v = {a: [r["req"][k][f] for r in R if r["arm"] == a and not r.get("err")] for a in O}
    print("%-20s" % s[0] + "".join("%10s" % ("%.0f" % st.median(v[a]) if v[a] else "-") for a in O) + "   " + "  ".join(str(["%+.1f%%" % (100 * (b / a - 1)) for a, b in zip(v["today"], v[x])]) for x in O[1:]), flush=True)
for i in range(N):
    v = {tuple(q["sha"] for q in r["req"]) for r in R if r["round"] == i and not r.get("err")}; ok = ok and len(v) == 1; print("TEXT round %d: %s" % (i, "identical in all arms" if len(v) == 1 else v), flush=True)
purge(); p, f, _ = launch("both", os.path.join(OUT, "cancel.log")); s = leave(1000000, 3); s.close(); time.sleep(3); a = disk(); time.sleep(3); b = disk(); q = http("completion", {"prompt": src[1300000:1330000], "n_predict": 4, "cache_prompt": False})
print("CANCEL: %.1f MB read in 3 s after the client left; the next request ran at %.0f tok/s" % (b[0] - a[0], q["timings"]["prompt_per_second"]), flush=True)
s = leave(1500000, 1.5); rc = ctrl_c(p); f.close(); print("STOP in the middle of a prompt: exit code and seconds", rc, re.findall(r"~llama_row_lookahead: (.*)", open(os.path.join(OUT, "cancel.log"), errors="replace").read()), flush=True); ok = ok and rc[0] == 0
eng = all(bool(r["ahead"]) == (r["arm"] in ("patch", "both")) and any("was read into" in x for x in r["whole"]) == (r["arm"] == "both") for r in rows if not r.get("err")); print("the patch ran only in its own arm:", eng, "\nRESULT", "OK" if ok and eng else "FAILED", flush=True); sys.exit(0 if ok and eng else 1)
