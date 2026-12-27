#!/usr/bin/env python3
"""steps.py: writing speed of Qwen4 UD-Q4_K_XL with our ROCm build on a Strix Halo PC with 512 MiB set aside for graphics (AMD CI, Windows): one switch at a time. Standard library only.
python -u steps.py ROOT OUTDIR"""
import ctypes, json, os, re, subprocess, sys, threading, time
R, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); os.makedirs(OUT, exist_ok=True)
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
P = json.load(open(os.path.join(R, "w", "out", "plan.json"), encoding="utf-8")); A = {a["name"]: a for g in P["groups"] if g["name"] == "q4q4" for a in g["arms"]}
STATS = {"GGML_CUDA_INPUT_BATCH_STATS": "1"}
def arm(name, base="U", env=None, setf=None):
    a = json.loads(json.dumps(A[base])); a["name"] = name; a["env"].update(env or {}); c = a["cmd"]
    for f, v in (setf or {}).items():
        if f in c: c[c.index(f) + 1] = v
        else: c += [f, v]
    return a
IN = {"GGML_CUDA_INPUT_BATCH": "1", **STATS}; JOIN = {"LLAMA_RS_PENDING_FIRST": "1", "GGML_CUDA_GET_ROWS_JOIN": "1"}; ALL = {**IN, **JOIN, "GGML_HIP_STEP_FUSE": "1"}
C = {"-c": "1048576", "--load-mode": "none"}   # Vulkan's context, and no mapping of the weights while loading
FULL = ["pp8k", "pp32k", "d0", "d16k", "chat", "many"]
RUNS = (("main", [arm("Uvk", "Uvk"), arm("U"), arm("F", env=ALL), arm("Vub", "Uvk", setf={"--ubatch-size": "2048"})], 2, FULL),
        ("once", [arm("I", env=IN), arm("G0", env={"GGML_CUDA_DISABLE_GRAPHS": "1"})], 1, ["d0", "d16k", "chat"]),
        ("proof", [arm("dbg", env={"GGML_CUDA_GRAPH_DEBUG": "1"}, setf={"--verbosity": "5"})], 1, ["d0"]),
        ("ctx", [dict(arm("C", env=ALL, setf=C), ready_s=420)], 1, ["pp8k", "d0", "chat"]))   # last: Vulkan's context may be refused here
class MS(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
RAM = []; go = [True]
def ram():   # free RAM and free commit, MiB, ten times a second
    while go[0] and os.name == "nt":
        m = MS(); m.n = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); RAM.append((time.time(), m.ap >> 20, m.apf >> 20)); time.sleep(.1)
bench = os.path.join(R, "xe", "h8bench.py"); e = dict(os.environ, PYTHONUTF8="1", QB_NDEC="256"); rc = 0
STOP = os.path.join(OUT, "stop"); GM = os.path.join(OUT, "gpu_mem.csv")
if not os.environ.get("ONLY_SUMMARY"):
    threading.Thread(target=ram, daemon=True).start(); pm = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_mem.ps1"), "-Out", GM, "-Stop", STOP])
for name, arms, rounds, scens in RUNS:
    q = os.path.join(OUT, "plan_%s.json" % name); json.dump(dict(P, rounds=rounds, scens=scens, groups=[{"name": "q4q4", "arms": arms, "rounds": rounds}]), open(q, "w", encoding="utf-8"), indent=1)
    if os.environ.get("ONLY_SUMMARY"): continue
    r = subprocess.call([sys.executable, "-X", "utf8", "-u", bench, "run", q, os.path.join(OUT, name)], env=e); print(name, "rc", r, flush=True); rc |= r
if not os.environ.get("ONLY_SUMMARY"):
    go[0] = False; open(STOP, "w").close(); open(os.path.join(OUT, "ram.csv"), "w").write("\n".join("%.1f;%d;%d" % x for x in RAM))
elif os.path.exists(os.path.join(OUT, "ram.csv")): RAM = [tuple(float(y) for y in l.split(";")) for l in open(os.path.join(OUT, "ram.csv"))]
def rows(n):
    f = os.path.join(OUT, n, "q4q4", "rows.jsonl"); return [json.loads(l) for l in open(f, encoding="utf-8")] if os.path.exists(f) else []
B = rows("main") + rows("once") + rows("ctx"); T = {}
for r in B:
    if r.get("status") == "ok" and r.get("srv_dec") and r.get("srv_n", 0) > 60:
        t = T.setdefault((r["arm"], r["scen"]), [0, 0, 0, []]); t[0] += r["srv_n"] / r["srv_dec"] * 1000; t[1] += r["srv_n"] - (r.get("draft_acc") or 0); t[2] += r["srv_n"]; t[3].append(r["srv_dec"])
L = ["arm  cell  tokens/s(all)  ms/step  tokens/step  requests"]
for (a, s), t in sorted(T.items()): L.append("%-4s %-5s %8.2f %8.2f %6.2f  %s" % (a, s, t[2] / t[0] * 1000, t[0] / t[1], t[2] / t[1], len(t[3])))
for a in dict.fromkeys(a for a, _ in T):
    c = [s for s in ("d0", "d16k", "chat", "many") if (a, s) in T and ("Uvk", s) in T]; v = [(T["Uvk", s][0] / T["Uvk", s][1]) / (T[a, s][0] / T[a, s][1]) for s in c]
    if c: L.append("SPEED PER STEP %-4s against Vulkan: %s mean %.3f" % (a, dict(zip(c, [round(x, 3) for x in v])), sum(v) / len(v)))
for k in ("pp8k", "pp32k"):
    for a in dict.fromkeys(r["arm"] for r in B): 
        x = [round(r["srv_pp"]) for r in B if r["arm"] == a and r.get("scen") == k and r.get("srv_pp")]
        if x: L.append("PROMPT %-5s %-4s tokens/s %s" % (k, a, x))
G = []
if os.path.exists(GM): G = [tuple(float(y) for y in l.split(";")) for l in open(GM, encoding="ascii", errors="replace") if l.count(";") == 2]
S_ = {}
for r in B + rows("proof"):
    if r.get("t_launch"): S_[r["arm"], r["round"], r["t_launch"]] = r
K_ = sorted(S_, key=lambda k: k[2])
for i, k in enumerate(K_):
    r = S_[k]; t = k[2]; e_ = K_[i + 1][2] - 5 if i + 1 < len(K_) else t + 400; ld = t + (r.get("load_s") or 0); lo = [x for x in RAM if t <= x[0] <= ld]; al = [x for x in RAM if t <= x[0] <= e_]; gg = [x for x in G if t <= x[0] <= e_]
    L.append("START %-4s round %d %s ready s %s | lowest free RAM while loading %s, later %s | lowest free commit %s | graphics memory dedicated %s shared %s" % (k[0], k[1], r.get("status"), r.get("load_s"), min([x[1] for x in lo] or [None]), min([x[1] for x in al if x[0] > ld] or [None]), min([x[2] for x in al] or [None]), max([x[1] for x in gg] or [None]), max([x[2] for x in gg] or [None])))
for n in ("main", "once", "proof", "ctx"):
    D = os.path.join(OUT, n, "q4q4")
    for f in sorted(os.listdir(D)) if os.path.isdir(D) else []:
        if not f.startswith("srv_"): continue
        x = open(os.path.join(D, f), encoding="utf-8", errors="replace").read(); m = re.findall(r"#calls\(b,g,a\) = *(\d+) +(\d+) +(\d+).*?dur\(b,g,a\) = ([\d.]+), ([\d.]+), ([\d.]+) ms", x)
        L.append("%s draft ms per step %s | input batches: %s | step kernels: %d lines | graph lines: %d | bad: %s" % (f, round(float(m[-1][4]) / int(m[-1][1]), 2) if m else None, (re.findall(r"(\d+ input batches, \d+ inputs)", x) or ["none"])[-1], len(re.findall(r"GGML_HIP_STEP_FUSE=1\)", x)), len(re.findall(r"(?i)cuda graph|graph capture|captur", x)), re.findall(r".*(?:hipGraphLaunch|out of memory|assert|failed).*", x)[:3]))
open(os.path.join(OUT, "SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L), flush=True); print("=== STEPS DONE rc", rc, "===", flush=True); sys.exit(rc)
