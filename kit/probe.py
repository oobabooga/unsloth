import glob, hashlib, json, os, re, subprocess, sys, threading, time, urllib.request, zipfile, tarfile
W = os.path.abspath(sys.argv[1]); LIM = float(sys.argv[2]) * 60; WIN = os.name == "nt"; T0 = time.time()
TAG = "b13729-mix-8561dd4"; U = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-" % (TAG, TAG)
HFR = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/"
O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
def say(*a): print("[%5d]" % (time.time() - T0), *a, flush=True)
def fetch(u, p):
    for i in range(6):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(p, "wb") as o:
                while b := r.read(1 << 22): o.write(b); h.update(b)
            return h.hexdigest()
        except OSError as e: say("again", os.path.basename(p), type(e).__name__); time.sleep(8)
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
T = [threading.Thread(target=g, args=a) for a in ((lambda: B.update(vk=pkg("vulkan", "vk")),), (lambda: B.update(roc=pkg("rocm-gfx1151", "roc")),), (model, M, "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32"), (model, D, "9eba819938efccfd6044f8af84e3bbfddc639a2bcf32ebc36420e6a649191919"))]
[t.start() for t in T]; [t.join() for t in T]
if "vk" not in B: raise SystemExit(1)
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
P = {}
def ops(f, a, b):
    s = {}; tot = 0; L = open(f, encoding="utf-8", errors="replace").read()[a:b]
    for m in re.finditer(r"^(.*?): (\d+) x [\d.e+]+ us = ([\d.e+]+) us", L, re.M):
        k = re.sub(r"\b\d{4,}\b", "KV", m[1]); x = s.setdefault(k, [0, 0.0]); x[0] += int(m[2]); x[1] += float(m[3]) / 1000; tot += float(m[3]) / 1000
    return tot, sorted(s.items(), key=lambda z: -z[1][1])
R = []
def arm(name, rnd, lens, env=None, extra=(), b="vk", fa="on", write=True):
    if time.time() - T0 > LIM: say("no time", name); return
    dev = "Vulkan0" if b == "vk" else "ROCm0"; f = O + "/srv_%s_%d.log" % (name, rnd); port = 18500 + len(R) % 50
    e = dict(os.environ, LLAMA_GRAMMAR_INDEX="1", LLAMA_GRAMMAR_TILES="1", **(env or {})); e["PATH"] = os.pathsep.join([os.path.dirname(B[b])] + (RT if b == "roc" else []) + [e["PATH"]])
    c = [B[b], "-m", os.path.join(W, M), "--host", "127.0.0.1", "--port", str(port), "--parallel", "4", "--flash-attn", fa, "--no-context-shift", "-c", "131072", "-ngl", "-1", "--fit", "off", "--metrics", "--kv-unified", "--threads", "2", "--jinja", "--verbosity", "4", "--model-draft", os.path.join(W, D), "--spec-draft-device", dev, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "4", "--device", dev, "--load-mode", "none", *extra]
    r = dict(arm=name, round=rnd); R.append(r); q = subprocess.Popen(c, stdout=open(f, "wb"), stderr=subprocess.STDOUT, env=e)
    try:
        t = time.time()
        while True:
            if q.poll() is not None or time.time() - t > 240: r["error"] = "no server rc %s" % q.poll(); return
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2); break
            except OSError: time.sleep(0.5)
        post(port, "/completion", dict(prompt=text(1500, 1), n_predict=8, temperature=0, cache_prompt=False))
        for n in lens:
            a = os.path.getsize(f); z = post(port, "/completion", dict(prompt="Summarize these entries.\n" + text(n, 7 + rnd * 0) + "\nSummary:", n_predict=48, temperature=0, seed=1, cache_prompt=False, id_slot=0)); x = z["timings"]
            r["p%dk" % (n // 1000)] = round(x["prompt_per_second"], 1); r["n%dk" % (n // 1000)] = x["prompt_n"]; r["t%dk" % (n // 1000)] = hashlib.sha256(z["content"].encode()).hexdigest()[:8]
            if "GGML_VK_PERF_LOGGER" in (env or {}):
                time.sleep(1); tot, s = ops(f, a, None); say("OPS", name, n, "total ms %.0f" % tot, "prompt ms %.0f" % x["prompt_ms"]); [say("   %8.1f ms %6d x  %s" % (v[1], v[0], k[:230])) for k, v in s[:22]]
        if write:
            w = [post(port, "/v1/chat/completions", dict(messages=[dict(role="user", content=m)], max_tokens=384, temperature=0, seed=1, cache_prompt=False)) for m in ("Write a story about a lighthouse keeper who finds a map.", "Explain how a heat pump works, step by step.")]
            r["write"] = round(sum(y["timings"]["predicted_n"] for y in w) / sum(y["timings"]["predicted_ms"] for y in w) * 1000, 1); r["words"] = hashlib.sha256("".join(str(y["choices"][0]["message"]) for y in w).encode()).hexdigest()[:8]
    except Exception as x: r["error"] = repr(x)[:200]
    finally:
        q.kill(); q.wait(); say(json.dumps(r)); json.dump(R, open(O + "/rows.json", "w"), indent=1); time.sleep(2)
        if r.get("error"): say(open(f, encoding="utf-8", errors="replace").read()[-1500:])
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "arms.py")).read())
say("done", len(R), E)
raise SystemExit(0 if not any("error" in r for r in R if r["arm"] == "base") else 1)
