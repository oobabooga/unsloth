"""inv.py : which commit between unsloth-zoo 2026.12.14 (0) and the frozen one (57) makes the Qwen3 4-bit step slower on this card, and which one moves the vision losses from step 3 on? Then the cells of Transformers 5.5.0."""
import glob, json, os, shutil, statistics as st, subprocess, sys, tempfile, threading, time
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.abspath(os.environ.get("TESTQ_OUT") or "out"); os.makedirs(OUT, exist_ok = True); T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush = True); S = os.pathsep
import torch
if not torch.cuda.is_available(): [compile(open(f, encoding = "utf-8").read(), f, "exec") for f in glob.glob(H + "/*.py")]; print("no card: rehearsal"); sys.exit(0)
W = tempfile.mkdtemp(prefix = "bis_"); 
if os.environ.get("TESTQ_STATE") == "base": print("the search runs once, in the other state"); sys.exit(0)
for d, v in {"core": ["unsloth==2026.12.17"], "zooB": ["unsloth_zoo==2026.12.14"], "t527": ["transformers==5.27.1"], "d527": ["trl==1.20.0"], "dep": ["peft==0.22.0", "accelerate==1.16.0", "datasets==5.2.0", "structlog"]}.items():
    q = [sys.executable, "-m", "pip", "install", "-q"] if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output = True).returncode == 0 else ["uv", "pip", "install", "-q", "--python", sys.executable]
    subprocess.run([*q, "--no-deps", "--target", f"{W}/{d}", *v], check = True)
shutil.unpack_archive(H + "/trees.tgz", W + "/trees"); C = open(W + "/trees/commits").read().split(); N = len(C); say("commits", N, torch.cuda.get_device_name(0))
REV = 1000   # the candidate without #4598 and #4609
FULL = open(W + "/trees/full").read().split()
def blob(f): import hashlib; d = open(f, "rb").read(); return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()
def tree(k, fast = False):   # the exact commit, proven file by file against git's own list; fast = plus the one file of the load fix #4696
    d = f"{W}/z{k}{'f' if fast else ''}"
    if not os.path.exists(d):
        shutil.copytree(W + "/trees/base", d); q = min(k, N)
        for i in range(1, q + 1):
            shutil.copytree(f"{W}/trees/ov/{i}", d, dirs_exist_ok = True, ignore = shutil.ignore_patterns("DELETED"))
            for x in open(f"{W}/trees/ov/{i}/DELETED").read().split(): os.remove(f"{d}/{x}")
        want = {l.split("\t")[1]: l.split()[2] for l in open(f"{W}/trees/ls/{q}").read().splitlines()}; have = {os.path.relpath(os.path.join(r, x), d) for r, _, fs in os.walk(d) for x in fs}
        bad = [x for x in want if x not in have or blob(f"{d}/{x}") != want[x]] + sorted(have - set(want)); say("TREE", k, "commit", FULL[q], "files as in git", len(want) - len([x for x in bad if x in want]), "of", len(want), "bad", bad[:3])
        if bad: say("ENDED: this tree is not the commit"); os._exit(4)
        if k == REV: shutil.copytree(W + "/trees/rev", d, dirs_exist_ok = True); say("TREE", k, "then compiler.py and common.py without #4598 and #4609")
        if fast: shutil.copy(W + "/trees/ov/52/unsloth_zoo/quantization_skip_names.py", d + "/unsloth_zoo/"); say("TREE", k, "then the load fix of #4696")
        shutil.copytree(W + "/zooB/unsloth_zoo_downloads", d + "/unsloth_zoo_downloads")
    return d
R = []
def run(cell, k, fast = False, tag = "", show = (), **more):
    z = tree(k, fast); n = f"{cell}_c{k}{'f' if fast else ''}{tag}"; i = 0
    while os.path.exists(f"{OUT}/{n}_{i}.log"): i += 1
    d = f"{W}/r_{n}_{i}"; os.makedirs(d); log = f"{OUT}/{n}_{i}.log"
    e = dict(os.environ, ARM = f"C{k}", PYTHONPATH = S.join([W + "/core", z, W + "/t527", W + "/d527", W + "/dep", *[x for x in os.environ.get("PYTHONPATH", "").split(S) if x and "unsloth" not in x]]), TORCHINDUCTOR_CACHE_DIR = z + "/ic", TRITON_CACHE_DIR = z + "/tc", UNSLOTH_COMPILE_LOCATION = d + "/cc", UNSLOTH_DISABLE_STATISTICS = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", WANDB_DISABLED = "true", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUTF8 = "1", MOE_DIR = W + "/moe_527"); e.update(more); e.pop("UNSLOTH_IS_PRESENT", None)
    clock, stop = [], threading.Event()
    def watch():
        while not stop.wait(1.5):
            try: clock.append([float(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader,nounits"], capture_output = True, text = True, timeout = 5).stdout.split(",")])
            except Exception: pass
    t = threading.Thread(target = watch); t.start()
    with open(log, "wb") as f:
        try: rc = subprocess.run([sys.executable, "-u", H + "/inv_cell.py", cell], cwd = d, env = e, stdout = f, stderr = subprocess.STDOUT, timeout = 900).returncode
        except subprocess.TimeoutExpired: rc = "TIME LIMIT"
    stop.set(); t.join(); text = open(log, encoding = "utf-8", errors = "replace").read().splitlines(); r = [json.loads(l[4:]) for l in text if l.startswith("REL {")]; r = r[-1] if r else {}
    busy = [c for c in clock if c[4] > 60]; q = [round(st.median(c[j] for c in busy)) for j in range(4)] if busy else None
    say("RUN", n, i, "candidate without 4598 4609" if k == REV else C[k - 1] if k else "2026.12.14", "rc", rc, {x: r.get(x) for x in ("ms", "spread", "load_s", "peak", "ids_1", "error") if x in r}, "loss", (r.get("loss") or [])[:4], (r.get("loss") or [])[-1:], "clock mem temp watt", q)
    [say("  ", l[:1500]) for l in text if l.startswith(("PATHS", "PROF", "WATCH"))]
    if rc: [say("  |", l[:240]) for l in text[-12:]]
    if not r and k in (0, N): say("ENDED: the base arms do not run"); os._exit(3)
    shutil.rmtree(d, ignore_errors = True); return r

def py(script, *a, noun = False, limit = 900):
    e = dict(os.environ, PYTHONPATH = S.join([W + "/t527", W + "/d527", W + "/dep"]), HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTORCH_ALLOC_CONF = "expandable_segments:True")
    r = subprocess.run([sys.executable, "-u", H + "/" + script, *a], cwd = W, env = e, capture_output = True, text = True, timeout = limit); t = (r.stdout + ("\n" + r.stderr[-1800:] if r.returncode else "")).splitlines()
    open(f"{OUT}/{script}_{a[0].split('/')[-1][:20]}.log", "w").write(r.stdout + r.stderr); [say("  ", l[:700]) for l in t if r.returncode or l.startswith(("CMP", "REF", "      ", "targets", "lora", "load"))]; say("DONE", script, "rc", r.returncode)
def part(name, f):
    try: f()
    except Exception as e: say("PART FAILED", name, type(e).__name__, str(e)[:300]); FAIL.append(name)
FAIL, X = [], {}
ms = lambda k, **e: run("sftq", k, STEPS = "36", **e).get("ms", 0)
def speed():
    a, b, r = [], [], []; F0 = dict(UNSLOTH_LORA_FIRST_PEFT = "0")
    for x in "ABRRBA" "AB": {"A": a, "B": b, "R": r}[x].append(ms({"A": 0, "B": N, "R": REV}[x]))
    X["slow"] = st.median(b) > 1.04 * st.median(a) and min(b) > max(a); X["cut"] = cut = (st.median(a) + st.median(b)) / 2
    say("ANSWER 1 step time: 2026.12.14", a, "candidate", b, "PROVEN" if X["slow"] else "not seen this time", "| candidate without 4598 and 4609", r)
    f = {"2026.12.14": [], "candidate": []}
    for x in "ABBA": f["2026.12.14" if x == "A" else "candidate"].append(ms(0 if x == "A" else N, **F0))
    say("ANSWER 2a step time with UNSLOTH_LORA_FIRST_PEFT=0", f)
    for k in (0, N, REV): run("sftq", k, tag = "p", STEPS = "14", PROF = "1")
    os.makedirs(OUT + "/code", exist_ok = True)
    for k in (0, N, REV):   # the code torch.compile wrote for each side
        fs = [x for x in glob.glob(tree(k) + "/ic/**/*.py", recursive = True)]; say("CODE", k, len(fs), "files", sum(open(x, errors = "replace").read().count("@triton.jit") for x in fs), "Triton kernels")
        subprocess.run(["tar", "-czf", f"{OUT}/code/c{k}.tgz", "-C", tree(k) + "/ic", *[os.path.relpath(x, tree(k) + "/ic") for x in fs]])
    if X["slow"]:
        lo, hi = 0, N
        first = [8, 9] if max(r) < cut else []
        while hi - lo > 1:
            k = first.pop(0) if first else (lo + hi) // 2
            if not lo < k < hi: continue
            v = [ms(k)]; v += [ms(k)] if abs(v[0] / cut - 1) < 0.03 or hi - lo < 4 else []; slow = min(v) > cut; say("SPEED commit", k, C[k - 1], v, "slow" if slow else "fast"); lo, hi = (lo, k) if slow else (k, hi)
        say("ANSWER 2b step time, first slow commit", hi, C[hi - 1], "before / after", [[ms(k) for k in (lo, hi)] for _ in range(2)])
def vision():
    D = lambda n: f"{W}/{n}"
    a1 = run("vis", 0, True, "", DUMP = D("old1")); b1 = run("vis", N, False, "", DUMP = D("new1")); a2 = run("vis", 0, True, "", DUMP = D("old2")); b2 = run("vis", N, False, "", DUMP = D("new2"))
    py("cmp.py", *(f"{D(p)}={D(q)}" for p, q in (("old1", "old2"), ("new1", "new2"), ("old1", "new1"))))
    a0 = run("vis", 0, True, "s", UNSLOTH_LORA_FIRST_PEFT = "0"); b0 = run("vis", N, False, "s", UNSLOTH_LORA_FIRST_PEFT = "0"); say("VISION with UNSLOTH_LORA_FIRST_PEFT=0: 2026.12.14", a0.get("loss"), "candidate", b0.get("loss"))
    r = run("vis", REV, False); say("VISION candidate without 4598 and 4609", r.get("loss"))
    third = lambda r: (r.get("loss") or [0, 0, 0])[2]; A, B = [third(a1), third(a2)], [third(b1), third(b2)]; say("VISION all losses: 2026.12.14", a1.get("loss"), a2.get("loss"), "candidate", b1.get("loss"), b2.get("loss"))
    if abs(st.mean(A) - st.mean(B)) > 3 * max(abs(A[0] - A[1]), abs(B[0] - B[1]), 1e-3):
        lo, hi = 0, N
        for k in (9, 8, 7):   # the two suspects first: #4598 is 8, #4609 is 9
            if not lo < k < hi: continue
            v = third(run("vis", k, True)); new = abs(v - st.mean(B)) < abs(v - st.mean(A)); say("VISION commit", k, C[k - 1], v, "as the candidate" if new else "as 2026.12.14"); lo, hi = (lo, k) if new else (k, hi)
        while hi - lo > 1:
            k = (lo + hi) // 2; v = third(run("vis", k, True)); new = abs(v - st.mean(B)) < abs(v - st.mean(A)); say("VISION commit", k, C[k - 1], v, "as the candidate" if new else "as 2026.12.14"); lo, hi = (lo, k) if new else (k, hi)
        say("ANSWER 3 vision, first commit with the new losses", hi, C[hi - 1])
    else: say("ANSWER 3 vision: no difference beyond noise with the load fix in both")
def rest():
    for k in (0, N, N, 0): run("save", k)
    subprocess.run([sys.executable, H + "/moe.py", W + "/moe_527", "medium"], cwd = W, env = dict(os.environ, SMALL = "1", PYTHONPATH = S.join(W + "/" + x for x in ("core", "zooA", "t527", "d527", "dep"))), capture_output = True)
    for k in (0, N, N, 0): run("moe", k)
    say("drive rc", subprocess.run([sys.executable, "-u", H + "/drive.py", "rtx50", "550"], cwd = H).returncode)
G = {(v, c): [] for v in "ABR" for c in "FW"}; keep = {}; NAME = dict(A = "2026.12.14", B = "candidate", R = "candidate without 4598 4609")
for i, (v, c) in enumerate(["AF", "BF", "RF", "BW", "AW", "BF", "RF", "AF", "AW", "BW", "RF", "AF", "BF", "AW", "BW", "BF", "AF", "RF", "BW", "AW"]):
    if c == "F":   # an empty cache; the next warm run of this version takes over what this one compiled
        if v in keep: shutil.rmtree(keep[v], ignore_errors = True)
        keep[v] = f"{W}/cache{i}"; os.makedirs(keep[v])
    f = keep[v]; r = run("vis", dict(A = 0, B = N, R = REV)[v], v == "A", WATCH = f"{OUT}/watch_{i + 1}_{v}{c}.json", TORCHINDUCTOR_CACHE_DIR = f + "/ic", TRITON_CACHE_DIR = f + "/tc"); l = r.get("loss"); G[v, c].append(l); say("VISN", i + 1, NAME[v], "fresh" if c == "F" else "warm", r.get("ms"), l)
def two(name, a, b):
    o = lambda l: (l[-1], round(st.mean(l[3:]), 4)); a, b = [o(l) for l in a if l], [o(l) for l in b if l]
    for j, w in enumerate(("step 10", "mean of steps 4 to 10")):
        x, y = sorted(q[j] for q in a), sorted(q[j] for q in b); say("ANSWER", name, w, "| 2026.12.14", x, "| candidate", y, "|", "SEPARATE" if x and y and (x[-1] < y[0] or y[-1] < x[0]) else "overlap", "| difference of the means", round(st.mean(y) - st.mean(x), 4) if x and y else None)
two("fresh", G["A", "F"], G["B", "F"]); two("warm", G["A", "W"], G["B", "W"]); two("fresh, but the second arm without 4598 and 4609", G["A", "F"], G["R", "F"]); say("INVDONE"); sys.exit(0)
