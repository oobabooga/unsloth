import glob, hashlib, http.client, json, os, re, subprocess, sys, threading, time, urllib.request, zipfile, tarfile
W = os.path.abspath(sys.argv[1]); LIM = float(sys.argv[2]) * 60; WIN = os.name == "nt"; T0 = time.time()
TAG = os.environ.get("VK_TAG", "b13729-mix-8561dd4"); U = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-" % (TAG, TAG)
HFR = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/"
O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
def say(*a): print("[%5d]" % (time.time() - T0), *a, flush=True)
def fetch(u, p):   # goes on where it stopped; a connection below 4 MB/s over 40 s is opened again
    n = 0; h = hashlib.sha256(); bad = 0; o = open(p, "wb")
    while bad < 40:
        try:
            q = urllib.request.Request(u, headers={"User-Agent": "bench-fetch/1.0", **({"Range": "bytes=%d-" % n} if n else {})})
            with urllib.request.urlopen(q, timeout=40) as r:
                if n and r.status != 206: n = 0; h = hashlib.sha256(); o.seek(0); o.truncate()
                size = n + int(r.headers.get("Content-Length") or 0); t, a = time.time(), n
                while b := r.read(1 << 20):
                    o.write(b); h.update(b); n += len(b)
                    if time.time() - t > 40:
                        if n - a < 160 << 20 and size - n > 64 << 20 and bad < 30: raise OSError("slow")
                        t, a = time.time(), n
            if n >= size: o.close(); return h.hexdigest()
            raise OSError("short")
        except (OSError, http.client.HTTPException) as e: bad += 1; say("again", os.path.basename(p), n >> 20, "MiB", type(e).__name__, str(e)[:60]); time.sleep(4)
    raise SystemExit("not fetched " + p)
def pkg(name, key):
    ext = ".zip" if WIN else ".tar.gz"; p = os.path.join(W, key + ext); say(name, fetch(U + ("windows" if WIN else "linux") + "-x64-" + name + ext, p)); d = os.path.join(W, "bin_" + key)
    (zipfile.ZipFile(p) if WIN else tarfile.open(p)).extractall(d)
    return glob.glob(d + "/**/llama-server" + (".exe" if WIN else ""), recursive=True)[0]
B, E = {}, []
def g(f, *a):
    try: f(*a)
    except BaseException as e: E.append(repr(e)); say("FAILED", repr(e))
def model(n, s):
    h = fetch(HFR + n, os.path.join(W, n)); say(n, h == s)
    if h != s: raise SystemExit("sha")
M, D = "gemma-4-E2B-it-UD-Q4_K_XL.gguf", "mtp-gemma-4-E2B-it.gguf"
T = [threading.Thread(target=g, args=a) for a in ((lambda: B.update(vk=pkg("vulkan", "vk")),), (lambda: os.environ.get("NOROC") or B.update(roc=pkg(os.environ.get("VK_ROC", "rocm-gfx1151"), "roc")),), (model, M, "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32"), (model, D, "9eba819938efccfd6044f8af84e3bbfddc639a2bcf32ebc36420e6a649191919"))]
[t.start() for t in T]; [t.join() for t in T]
if "vk" not in B: raise SystemExit(1)
import shutil
if os.environ.get("VK_LIB"):   # the same package with another Vulkan library
    d = os.path.join(W, "bin_vp"); shutil.copytree(os.path.dirname(B["vk"]), d, symlinks=True); L = glob.glob(d + "/libggml-vulkan*.so*") + glob.glob(d + "/ggml-vulkan.dll"); say("replaced", L); [os.remove(x) for x in L]; [shutil.copy(os.environ["VK_LIB"], x) for x in L]; B["vp"] = os.path.join(d, os.path.basename(B["vk"]))
try:
    v = subprocess.run([r"C:\Windows\System32\vulkaninfo.exe" if WIN else "vulkaninfo"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120).stdout; open(O + "/vulkaninfo.txt", "w", encoding="utf-8").write(v)
    for l in v.splitlines():
        if re.search(r"maxComputeSharedMemorySize|driverVersion|driverInfo|driverName|deviceName|driverID|shaderCoreCount|maxComputeWorkGroupInvocations|[mM](in|ax)SubgroupSize", l): say(l.strip())
except Exception as e: say("vulkaninfo", repr(e))
RT = [x for x in (r"C:\ROCm\10.1.0\Lib\site-packages\_rocm_sdk_devel\bin",) if os.path.isdir(x)] if WIN else []
say("rocm runtime", RT)
WORDS = ["river", "stone", "market", "winter", "garden", "copper", "signal", "bridge", "harbor", "letter", "engine", "forest", "museum", "ladder", "candle", "planet"]
def text(n, seed):
    import random
    r = random.Random(seed); o = []
    while len(o) * 24 < n: o.append("Entry %d: the %s near the %s was moved to the %s on day %d." % (len(o) + 1, r.choice(WORDS), r.choice(WORDS), r.choice(WORDS), r.randrange(1, 365)))
    return " ".join(o)
def post(port, path, d, t=900): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), json.dumps(d).encode(), {"Content-Type": "application/json"}), timeout=t).read())
def card(pid):   # MiB of graphics memory of the server, dedicated and shared
    if not WIN: return None
    c = "$d=(Get-Counter '\\GPU Process Memory(pid_%d_*)\\Dedicated Usage','\\GPU Process Memory(pid_%d_*)\\Shared Usage').CounterSamples; '{0:F0}' -f (($d|Measure-Object CookedValue -Sum).Sum/1MB)" % (pid, pid)
    try: return int(subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True, timeout=90).stdout.strip())
    except Exception as e: say("card", repr(e))
def sysmem(tag, pid=0):   # what the machine still has: RAM, and graphics memory of the card and of the server, in MiB
    try:
        if WIN:
            import ctypes
            class S(ctypes.Structure): _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in ("ram total", "ram available", "commit limit", "commit available", "v1", "v2", "v3")]
            x = S(); x.n = ctypes.sizeof(S); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x)); o = {k: getattr(x, k) >> 20 for k in ("ram total", "ram available", "commit limit", "commit available")}
            c = r"foreach($q in '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage'%s){try{'{0}|{1:F0}' -f $q,(((Get-Counter $q -EA Stop).CounterSamples|Measure-Object CookedValue -Sum).Sum/1MB)}catch{}}; Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -EA SilentlyContinue|%%{if($_.'HardwareInformation.qwMemorySize'){'registry dedicated total|{0:F0}' -f ($_.'HardwareInformation.qwMemorySize'/1MB)}}" % (r",'\GPU Process Memory(pid_%d_*)\Dedicated Usage','\GPU Process Memory(pid_%d_*)\Shared Usage','\Process(llama-server*)\Working Set'" % (pid, pid) if pid else "")
            for l in subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True, timeout=120).stdout.splitlines():
                if "|" in l: k, v = l.rsplit("|", 1); o[k.strip("\\")] = int(v or 0)
        else:
            m = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}; o = {k: m[k] for k in ("MemTotal", "MemFree", "MemAvailable", "SwapFree")}
            for d in glob.glob("/sys/class/drm/card*/device/mem_info_*"):
                if d.endswith(("_used", "_total")): o[os.path.basename(d)[9:]] = int(open(d).read()) >> 20
            if pid: o["server RSS"] = int(re.search(r"VmRSS:\s*(\d+)", open("/proc/%d/status" % pid).read())[1]) >> 10
        say("SYSMEM", tag, json.dumps(o)); return o
    except Exception as e: say("SYSMEM", tag, "failed", repr(e)[:200])
def ops(f, a, b):
    s = {}; tot = 0; L = open(f, encoding="utf-8", errors="replace").read()[a:b]
    for m in re.finditer(r"^(.*?): (\d+) x [\d.e+]+ us = ([\d.e+]+) us", L, re.M):
        k = re.sub(r"\b\d{4,}\b", "KV", m[1]); x = s.setdefault(k, [0, 0.0]); x[0] += int(m[2]); x[1] += float(m[3]) / 1000; tot += float(m[3]) / 1000
    return tot, sorted(s.items(), key=lambda z: -z[1][1])
R = []
def arm(name, rnd, lens, env=None, extra=(), b="vk", fa="on", write=True, m=None):
    if time.time() - T0 > LIM: say("no time", name); return
    dev = "ROCm0" if b == "roc" else "Vulkan0"; f = O + "/srv_%s_%d.log" % (name, rnd); port = 18500 + len(R) % 50
    e = dict(os.environ, LLAMA_GRAMMAR_INDEX="1", LLAMA_GRAMMAR_TILES="1", **(env or {})); e["PATH"] = os.pathsep.join([os.path.dirname(B[b])] + (RT if b == "roc" else []) + [e["PATH"]])
    c = [B[b], "-m", os.path.join(W, m or M), "--host", "127.0.0.1", "--port", str(port), "--parallel", "4", "--flash-attn", fa, "--no-context-shift", "-c", "131072", "-ngl", "-1", "--fit", "off", "--metrics", "--kv-unified", "--threads", "2", "--jinja", "--verbosity", "4", *([] if m else ["--model-draft", os.path.join(W, D), "--spec-draft-device", dev, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "4"]), "--device", dev, "--load-mode", "none", *extra]
    r = dict(arm=name, round=rnd); R.append(r); os.environ.get("VK_CARD") and rnd == 0 and sysmem(name + " before the start"); q = subprocess.Popen(c, stdout=open(f, "wb"), stderr=subprocess.STDOUT, env=e)
    try:
        t = time.time()
        while True:
            if q.poll() is not None or time.time() - t > 240: r["error"] = "no server rc %s" % q.poll(); return
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2); break
            except OSError: time.sleep(0.5)
        post(port, "/completion", dict(prompt=text(1500, 1), n_predict=8, temperature=0, cache_prompt=False)); os.environ.get("VK_CARD") and rnd == 0 and sysmem(name + " loaded", q.pid)
        for n in lens:
            a = os.path.getsize(f); z = post(port, "/completion", dict(prompt="Summarize these entries.\n" + text(n, 7 + rnd * 0) + "\nSummary:", n_predict=48, temperature=0, seed=1, cache_prompt=False, id_slot=0)); x = z["timings"]
            r["p%dk" % (n // 1000)] = round(x["prompt_per_second"], 1); r["n%dk" % (n // 1000)] = x["prompt_n"]; r["t%dk" % (n // 1000)] = hashlib.sha256(z["content"].encode()).hexdigest()[:8]
            r.setdefault("text", {})[str(n)] = z["content"]
            if "GGML_VK_PERF_LOGGER" in (env or {}):
                time.sleep(1); tot, s = ops(f, a, None); say("OPS", name, n, "total ms %.0f" % tot, "prompt ms %.0f" % x["prompt_ms"]); [say("   %8.1f ms %6d x  %s" % (v[1], v[0], k[:230])) for k, v in s[:22]]
        if write and os.environ.get("PROBS"):
            for n in (7500, 31000):
                z = post(port, "/completion", dict(prompt="Summarize these entries.\n" + text(n, 7) + "\nSummary:", n_predict=1, n_probs=40, temperature=0, seed=1, cache_prompt=False, id_slot=0)); r.setdefault("probs", {})[str(n)] = {str(x["id"]): x["logprob"] for x in z["completion_probabilities"][0]["top_logprobs"]}
        if write:
            w = [post(port, "/v1/chat/completions", dict(messages=[dict(role="user", content=m)], max_tokens=384, temperature=0, seed=1, cache_prompt=False)) for m in ("Write a story about a lighthouse keeper who finds a map.", "Explain how a heat pump works, step by step.")]
            r["write"] = round(sum(y["timings"]["predicted_n"] for y in w) / sum(y["timings"]["predicted_ms"] for y in w) * 1000, 1); r["words"] = hashlib.sha256("".join(str(y["choices"][0]["message"]) for y in w).encode()).hexdigest()[:8]
        if os.environ.get("VK_CARD"): r["card"] = card(q.pid); rnd == 0 and sysmem(name + " after its prompts", q.pid)
    except Exception as x: r["error"] = repr(x)[:200]
    finally:
        r["exit"] = q.poll(); q.kill(); q.wait(); r["direct"] = open(f, encoding="utf-8", errors="replace").read().count("selected direct512"); r["seconds"] = round(time.time() - T0); say(json.dumps({k: v for k, v in r.items() if k not in ("text", "probs")})); json.dump(R, open(O + "/rows.json", "w"), indent=1); time.sleep(2)
        if r.get("error"): say(open(f, encoding="utf-8", errors="replace").read()[-1500:])
        if os.environ.get("VK_STOP") and r.get("error"): say("STOPPED: a server died, exit code", r["exit"]); os._exit(5)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("VK_ARMS", "arms.py"))).read())
say("done", len(R), E)
raise SystemExit(0 if not any("error" in r for r in R if r["arm"] == "base") else 1)
