# SPDX-License-Identifier: AGPL-3.0-only
"""launch.py PKG MODELDIR PLANS.json NAME... : Studio's launch of a 12 / 16 GB Radeon on this processor, many starts: does it crash, is the first reply right?
The card is held to the size with --fit-target (free memory less the size). Arms: pub = the package as published (N starts), avx2 = without its seven AVX-512 files (NC starts)."""
import collections, ctypes, json, os, re, subprocess as sp, sys, time, urllib.request as U
P, MD, PL, names = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), json.load(open(sys.argv[3])), sys.argv[4:]; PORT = 18771; W = os.getcwd(); N, NC = int(os.environ.get("N", 10)), int(os.environ.get("NC", 2)); os.makedirs("out", exist_ok=True); os.makedirs("slots", exist_ok=True); open("key.txt", "w").write("localtest\n")
V = "skylakex cannonlake cascadelake icelake cooperlake zen4 sapphirerapids".split(); P2 = W + "/noavx512"; sp.run(["cp", "-rs", P + "/.", P2]) if not os.path.isdir(P2) else None
if os.path.islink(P2 + "/llama-server"): os.remove(P2 + "/llama-server"); sp.run(["cp", P + "/llama-server", P2])
for v in V:
    try: os.remove(P2 + "/libggml-cpu-%s.so" % v)
    except OSError: pass
free = int(sp.run([sys.executable, "-c", "import ctypes,glob;c=ctypes.CDLL(glob.glob('%s/libamdhip64.so*')[0]);f=ctypes.c_size_t();t=ctypes.c_size_t();c.hipMemGetInfo(ctypes.byref(f),ctypes.byref(t));print(f.value>>20)" % P], env=dict(os.environ, LD_LIBRARY_PATH=P), capture_output=True, text=True).stdout or 0); print("free on the chip", free, "MiB", flush=True)
def post(p, b, t=300): return json.load(U.urlopen(U.Request("http://127.0.0.1:%d/%s" % (PORT, p), json.dumps(b).encode(), {"Content-Type": "application/json", "Authorization": "Bearer localtest"}), timeout=t))
TX = " ".join("Shelf %d holds %d books about %s." % (i, 7*i % 90 + 3, ("birds", "ships", "bridges", "tea", "maps")[i % 5]) for i in range(180)) + "\nHow many books does shelf 100 hold? Answer in one sentence."
def start(name, arm, n):
    D = P2 if arm == "avx2" else P; base, _, mod = name.partition("@"); p = PL[base]; a = [x.replace("@F:", MD + "/").replace("@SLOTS", W + "/slots").replace("@KEY", W + "/key.txt") for x in p["argv"]]; size = 11891 if "12" in base else 15900
    i = a.index("--fit-target") + 1 if "--fit-target" in a else 0; a = a[:i] + [str(max(0, free - size) + int(a[i]))] + a[i + 1:] if i else a; T_ = re.search(r"t(\d+)", mod)
    if "cpu" in mod:   # not Studio's launch: every expert on the processor, no expert cache
        for k, y in (("--moe-cache-mib", "0"), ("--fit", "off"), ("-c", "32768")): a[a.index(k) + 1] = y
        a += ["-ngl", "99", "--n-cpu-moe", "99"]
    if "ngl0" in mod or "nodev" in mod:   # a user of the ROCm package who wants no layer on the card (GPU layers 0) / no card at all; no drafter
        for k, y in (("--moe-cache-mib", "0"), ("--fit", "off"), ("-c", "32768")):
            if k in a: a[a.index(k) + 1] = y
        b, i = [], 0
        while i < len(a):
            if a[i].startswith("--spec") or a[i] == "--model-draft": i += 1 if a[i] == "--spec-default" else 2; continue
            b.append(a[i]); i += 1
        a = b + ["-ngl", "0"] + (["--device", "none"] if "nodev" in mod else [])
    if T_: a += ["-t", T_[1]]
    lf = "out/%s_%s_%d.log" % (name, arm, n); t0 = time.time()
    s = sp.Popen([D + "/llama-server"] + a + ["--port", str(PORT)], env={**{k: v for k, v in os.environ.items() if not re.match("LLAMA_|GGML_", k)}, "LD_LIBRARY_PATH": D, "ROCR_VISIBLE_DEVICES": "0", **p["env"]}, stdout=open(lf, "w"), stderr=sp.STDOUT); r = {"at": "load"}
    try:
        while True:
            if s.poll() is not None: raise RuntimeError("ended")
            try: U.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2); break
            except Exception: time.sleep(.25)
            if time.time() - t0 > 400: raise RuntimeError("no start in 400 s")
        r["load"] = round(time.time() - t0, 1); m = open("/proc/%d/maps" % s.pid).read(); r["lib"] = sorted(set(re.findall(r"libggml-cpu-(\w+)\.so", m)))
        for q, c in (("short", "Name the capital of France, Japan and Peru."), ("long", TX))[:int(os.environ.get("QS", 2))]:
            r["at"] = q; j = post("v1/chat/completions", {"messages": [{"role": "user", "content": c}], "max_tokens": 200 if name[0] == "i" else 48, "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}}); m = j["choices"][0]["message"]; r[q] = ((m.get("reasoning_content") or "") + " || " if name[0] == "i" else "") + (m["content"] or ""); r[q + "_pp"] = round(j.get("timings", {}).get("prompt_per_second", 0))
        r["at"] = "ok"
    except Exception as e: r["err"] = "%s rc %s" % (e, s.poll())
    r["rc"] = s.poll(); s.terminate()
    try: s.wait(30)
    except sp.TimeoutExpired: s.kill(); s.wait()
    L = open(lf, errors="replace").read(); r["cpu"] = [x[-150:] for x in re.findall(r".*(?:on the CPU|CPU.*buffer size|n_threads = ).*", L)][:60]; os.system("gzip -f " + lf); return r
for name in names:
    R = {}
    for arm, k in (("pub", N), ("avx2", NC)):
        R[arm] = [start(name, arm, n) for n in range(k)]; json.dump(R, open("out/launch_%s.json" % name, "w"))
        c = collections.Counter(("%s at %s" % (r["err"], r["at"])) if "err" in r else "right through" for r in R[arm]); print("LAUNCH", name, arm, dict(c), "library", sorted({x for r in R[arm] for x in r.get("lib", [])}), "load s", [r.get("load") for r in R[arm]], flush=True)
        for q in ("short", "long")[:int(os.environ.get("QS", 2))]:
            for t, z in collections.Counter(r.get(q) for r in R[arm]).most_common(): print("   ", q, z, "x", repr(t)[:230], flush=True)
        if arm == "avx2" and R[arm]: print("    processor:", [x for x in R[arm][0]["cpu"]][:14], flush=True)
print("LAUNCHES DONE", flush=True)
