#!/usr/bin/env python3
"""job.py: published packages + public model. Qwen4 UD-Q4_K_XL on a Strix Halo PC (Windows): Studio's Vulkan launch, switches in groups, and the ROCm package beside it. Standard library only, no token.  python -u job.py --work DIR"""
import concurrent.futures as cf, ctypes, json, os, statistics as st, subprocess, sys, threading, time
import xe, qbench, h8bench
W = os.path.abspath(sys.argv[sys.argv.index("--work") + 1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas()
DRYJ = os.environ.get("JOB_DRY")   # a folder with arms.json: test of this script with a stand-in server
RAM = []; go = [True]; T0 = time.time(); END = T0 + 134 * 60
class MS(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
def ram():   # free RAM and free commit, MiB, ten times a second
    while go[0] and os.name == "nt":
        m = MS(); m.n = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); RAM.append((time.time(), m.ap >> 20, m.apf >> 20)); time.sleep(.1)
arms = {}; OUT_ = set()
if DRYJ: arms = json.load(open(os.path.join(DRYJ, "arms.json")))
else:
    A = {k: v for k, v in xe.ASSETS["windows"].items() if k in ("u", "unvk", "m")}
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()] + xe.model_jobs(W, ["q4q4"], False)[0][:2]
    with cf.ThreadPoolExecutor(6) as ex:
        rt = ex.submit(xe.rocm_runtime, W, O)
        for f in [ex.submit(xe.fetch, *j) for j in jobs]: xe.log(f.result())   # a failed download ends the job here
        rocm = rt.result()
    bins = {k: xe.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k)) for k, (u, _) in A.items()}
    for k, d in bins.items():
        if not xe.has_gpu(xe.probe(k, d, O, rocm if k == "m" else ()), vk=k == "unvk"):
            if k == "unvk": sys.exit("no Vulkan device")
            xe.log("%s lists no graphics chip, left out" % k); OUT_.add(k)
    os.environ.pop("ROCBLAS_TENSILE_LIBPATH", None)   # the packages bring their own files, as on a user's PC
    md = os.path.join(W, "m", "q4q4"); files = [os.path.join(md, os.path.basename(f[2])) for f in xe.MODELS["q4q4"][:2]]
    kc = os.path.join(W, "vkcache"); os.makedirs(kc, exist_ok=True)
    for n, x in json.load(open(os.path.join(xe.HERE, "studio_launches.json"), encoding="utf-8")).items():
        if x["bin"] in OUT_: continue
        d = bins[x["bin"]]; env = dict(x["env"], PATH=os.pathsep.join([d] + (list(rocm) if x["bin"] == "m" else []) + [os.environ.get("PATH", "")]))
        if x["bin"] == "unvk": env["GGML_VK_KERNEL_CACHE_DIR"] = kc
        arms[n] = {"name": n, "cmd": [os.path.join(d, "llama-server.exe"), "-m", files[0], "--host", "127.0.0.1", "--port", str(xe.PORT)] + x["argv"], "port": xe.PORT, "ready_s": 600,
                   "extra_body": xe.EX, "env": env, "files": files, "dropped": [], "studio_warm": x["bin"] != "m"}
        xe.log(n, " ".join(arms[n]["cmd"]), {k: v for k, v in env.items() if k != "PATH"})
threading.Thread(target=ram, daemon=True).start(); GM = os.path.join(O, "gpu_mem.csv"); STOP = os.path.join(O, "stop")
if os.name == "nt": subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(xe.HERE, "gpu_mem.ps1"), "-Out", GM, "-Stop", STOP])
P = json.load(open(os.path.join(xe.HERE, "prompts.json"), encoding="utf-8")); PP = P["rounds"][0]["pp8k"]; os.makedirs(os.path.join(O, "starts"), exist_ok=True)
S = open(os.path.join(O, "starts", "starts.jsonl"), "a", encoding="utf-8"); ST = []
def start(a, i):
    """one start as a user sees it: load, first word of a short question, an 8K prompt with 64 tokens of answer"""
    for f in a["files"]:
        with open(f, "rb") as h:
            while h.read(1 << 24): pass
    log = os.path.join(O, "starts", "srv_%s_%d.log" % (a["name"], i)); lf = open(log, "w", encoding="utf-8", errors="replace"); env = dict(os.environ); env.update(a["env"]); t = time.time(); r = {"arm": a["name"], "i": i, "t": round(t, 1)}
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen(a["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env, **kw); ok = False
    while time.time() - t < a["ready_s"] and p.poll() is None:
        if qbench.health(a["port"], "/health"): ok = True; break
        time.sleep(.2)
    r["ready_s"] = round(time.time() - t, 1)
    try:
        if not ok: raise RuntimeError("no server, exit code %s" % p.poll())
        q, _ = qbench.chat(a["port"], [{"role": "user", "content": "Name the capital of France in one sentence."}], 32, a["extra_body"]); r["first_word_s"] = round(r["ready_s"] + q["ttft"], 1); r["sha0"] = q["sha"]
        q, x = qbench.chat(a["port"], [{"role": "user", "content": PP}], 64, a["extra_body"]); r.update(pp=q.get("srv_pp"), dec=q.get("srv_dec"), sha=q["sha"], text=x[:200], ok=True)
    except Exception as e: r["err"] = str(e)[:200]
    te = time.time(); r["alive"] = p.poll() is None; r["ok"] = bool(r.get("ok")) and r["alive"]; h8bench.kill_tree(p); lf.close()
    for k, c in (("ram_load", (t, t + r["ready_s"])), ("ram_run", (t + r["ready_s"], te))):
        v = [q for q in RAM if c[0] <= q[0] <= c[1]]; r[k] = min([q[1] for q in v] or [None], key=lambda z: z or 0); r[k.replace("ram", "commit")] = min([q[2] for q in v] or [None], key=lambda z: z or 0)
    if not r["ok"]: r["tail"] = open(log, encoding="utf-8", errors="replace").read()[-700:]
    S.write(json.dumps(r) + "\n"); S.flush(); ST.append(r); xe.log("START", {k: v for k, v in r.items() if k != "text"}); time.sleep(4); return r["ok"]
rc = 0
def bench(name, names, rounds, scens):
    global rc
    p = os.path.join(O, "plan_%s.json" % name)
    json.dump({"prompts": os.path.join(xe.HERE, "prompts.json"), "rounds": rounds, "groups": [{"name": "q4q4", "arms": [arms[n] for n in names]}], "scens": scens, "mem": "none", "idle_mib": 10 ** 9}, open(p, "w", encoding="utf-8"), indent=1)
    r = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(xe.HERE, "h8bench.py"), "run", p, os.path.join(O, name)], env=dict(os.environ, PYTHONUTF8="1", QB_NDEC="256")); xe.log(name, "rc", r); rc |= r
start(dict(arms["GF"], name="cold"), 0); start(dict(arms["V"], name="cold"), 1)   # translate the shaders of all Vulkan arms once, not counted
B = None
for n in ("R", "RN", "RS"):   # which form of the ROCm launch starts at all on this PC
    if n in arms and any([start(arms[n], i) for i in (0, 1)]): B = n; break
xe.log("ROCm form that is measured:", B)
FULL = ["d0", "d16k", "chat", "pp8k", "pp32k", "many", "pp8kw"]
bench("main", ["V", "G", "F", "GF"] + ([B] if B else []) + ["V_aa"], 3, FULL)
if time.time() < END - 16 * 60: bench("once", ["T"] + (["M"] if "M" in arms else []), 2, FULL)
else: xe.log("SKIPPED once: time")
for i in range(2, 7):   # ten starts of ROCm in all with the three of "main"
    for n in ((B, "V") if i % 2 else ("V", B)):
        if n and time.time() < END - 5 * 60: start(arms[n], i)
go[0] = False; open(STOP, "w").close(); open(os.path.join(O, "ram.csv"), "w").write("\n".join("%.1f;%d;%d" % x for x in RAM))
R = []
for n in ("main", "once"):
    f = os.path.join(O, n, "q4q4", "rows.jsonl")
    if os.path.exists(f): R += [json.loads(l) for l in open(f, encoding="utf-8")]
L = ["ROCm form measured: %s" % B]; med = lambda v: st.median(v) if v else None
def refs(a): return ("V", "V_aa")
def pp(a, k): return [r["srv_pp"] for r in R if r["arm"] == a and r.get("scen") == k and r.get("srv_pp") and r.get("status") == "ok"]
names = list(dict.fromkeys(r["arm"] for r in R))
for k in ("pp8k", "pp32k", "d16k", "pp8kw"):
    for a in names:
        v = pp(a, k); b = med(sum((pp(x, k) for x in refs(a)), []))
        if v and b: L.append("PROMPT %-6s %-4s %s median %.0f = %.3fx of %s" % (k, a, [round(x) for x in v], med(v), med(v) / b, "+".join(refs(a))))
T = {}
for r in R:
    if r.get("status") == "ok" and r.get("srv_dec") and r.get("srv_n", 0) > 60 and r.get("scen") in ("d0", "d16k", "chat", "many"):
        t = T.setdefault((r["arm"], r["scen"]), [0, 0, 0]); t[0] += r["srv_n"] / r["srv_dec"] * 1000; t[1] += r["srv_n"] - (r.get("draft_acc") or 0); t[2] += r["srv_n"]
for a in names:
    rf = refs(a); c = [s for s in ("d0", "d16k", "chat", "many") if all((x, s) in T for x in rf + (a,))]; z = lambda s, i, j: sum(T[x, s][i] for x in rf) / sum(T[x, s][j] for x in rf)
    v = [z(s, 0, 1) / (T[a, s][0] / T[a, s][1]) for s in c]; w = [(T[a, s][2] / T[a, s][0]) / z(s, 2, 0) for s in c]
    if c: L.append("WRITING %-4s per step %s mean %.3f | tokens per second %s mean %.3f" % (a, dict(zip(c, [round(x, 3) for x in v])), sum(v) / len(v), [round(x, 3) for x in w], sum(w) / len(w)))
G_ = [tuple(float(y) for y in l.split(";")) for l in open(GM, encoding="ascii", errors="replace") if l.count(";") == 2] if os.path.exists(GM) else []
sh = {}
for x in R:
    if x.get("sha") and x.get("scen") in ("d0", "d16k", "chat"): sh.setdefault((x["scen"], x["round"], x.get("turn")), {})[x["arm"]] = x["sha"]
for a in names: L.append("WORDS %-4s same as V in %d of %d replies" % (a, sum(1 for d in sh.values() if a in d and d[a] == d.get("V")), sum(1 for d in sh.values() if a in d and "V" in d)))
S_ = sorted({(r["t_launch"], r["arm"], r["round"], r.get("load_s")) for r in R if r.get("t_launch")}, key=lambda x: x[0])
S_ = [max((y for y in S_ if y[0] == t), key=lambda y: y[3] or 0) for t in dict.fromkeys(x[0] for x in S_)]
for i, (t, a, n, ld) in enumerate(S_):
    e = S_[i + 1][0] - 5 if i + 1 < len(S_) else t + 400; q = [x for x in RAM if t <= x[0] <= e]; l_ = [x[1] for x in q if x[0] <= t + (ld or 0)]
    L.append("SESSION %-4s round %d ready s %s lowest free RAM loading %s, whole %s, lowest free commit %s MiB | graphics memory dedicated %s shared %s" % (a, n, ld, min(l_) if l_ else None, min(x[1] for x in q) if q else None, min(x[2] for x in q) if q else None, max([x[1] for x in G_ if t <= x[0] <= e] or [None], key=lambda z: z or 0), max([x[2] for x in G_ if t <= x[0] <= e] or [None], key=lambda z: z or 0)))
for a in dict.fromkeys(x["arm"] for x in ST):
    v = [x for x in ST if x["arm"] == a]; k = [x for x in v if x["ok"]]
    L.append("STARTS %-5s ok %d of %d | ready s %s | first word s %s | 8K prompt %s | lowest free RAM loading %s, later %s | commit %s | different answers %d / %d" % (a, len(k), len(v), med([x["ready_s"] for x in k]), med([x["first_word_s"] for x in k]), [round(x["pp"] or 0) for x in k], min([x["ram_load"] or 0 for x in k] or [0]), min([x["ram_run"] or 0 for x in k] or [0]), min([x["commit_run"] or 0 for x in k] or [0]), len({x["sha0"] for x in k}), len({x["sha"] for x in k})))
bad = [(r["arm"], r["round"], r.get("status"), r.get("scen"), r.get("err")) for r in R if r.get("status") not in ("ok", "prompt", "peak")]; L.append("BAD %d %s" % (len(bad), bad[:6]))
open(os.path.join(O, "SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L), flush=True); print("=== JOB DONE rc", rc, "===", flush=True); sys.exit(rc)
