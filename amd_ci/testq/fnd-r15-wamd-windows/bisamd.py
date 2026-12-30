"""bis.py : which commit between unsloth-zoo 2026.12.14 (0) and the frozen one (57) makes the Qwen3 4-bit step slower on this card, and which one moves the vision losses from step 3 on? Then the cells of Transformers 5.5.0."""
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
def tree(k, fast = False):   # fast = with the load fix of #4696 (one file), so that a vision model loads in seconds
    d = f"{W}/z{k}{'f' if fast else ''}"
    if not os.path.exists(d):
        shutil.copytree(W + "/trees/base", d); [shutil.copytree(f"{W}/trees/ov/{i}", d, dirs_exist_ok = True) for i in range(1, k + 1)]
        if fast: shutil.copy(W + "/trees/ov/52/unsloth_zoo/quantization_skip_names.py", d + "/unsloth_zoo/")
        shutil.copytree(W + "/zooB/unsloth_zoo_downloads", d + "/unsloth_zoo_downloads")
    return d
R = []
def run(cell, k, fast = False, tag = ""):
    z = tree(k, fast); n = f"{cell}_c{k}{'f' if fast else ''}{tag}"; i = 0
    while os.path.exists(f"{OUT}/{n}_{i}.log"): i += 1
    d = f"{W}/r_{n}_{i}"; os.makedirs(d); log = f"{OUT}/{n}_{i}.log"
    e = dict(os.environ, ARM = f"C{k}", PYTHONPATH = S.join([W + "/core", z, W + "/t527", W + "/d527", W + "/dep", *[x for x in os.environ.get("PYTHONPATH", "").split(S) if x and "unsloth" not in x]]), TORCHINDUCTOR_CACHE_DIR = z + "/ic", TRITON_CACHE_DIR = z + "/tc", UNSLOTH_COMPILE_LOCATION = d + "/cc", UNSLOTH_DISABLE_STATISTICS = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", WANDB_DISABLED = "true", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUTF8 = "1", MOE_DIR = W + "/moe_527"); e.pop("UNSLOTH_IS_PRESENT", None)
    clock, stop = [], threading.Event()
    def watch():
        while not stop.wait(1.5):
            try: clock.append([float(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader,nounits"], capture_output = True, text = True, timeout = 5).stdout.split(",")])
            except Exception: pass
    t = threading.Thread(target = watch); t.start()
    with open(log, "wb") as f:
        try: rc = subprocess.run([sys.executable, "-u", H + "/cell.py", cell], cwd = d, env = e, stdout = f, stderr = subprocess.STDOUT, timeout = 900).returncode
        except subprocess.TimeoutExpired: rc = "TIME LIMIT"
    stop.set(); t.join(); text = open(log, encoding = "utf-8", errors = "replace").read().splitlines(); r = [json.loads(l[4:]) for l in text if l.startswith("REL {")]; r = r[-1] if r else {}
    busy = [c for c in clock if c[4] > 60]; q = [round(st.median(c[j] for c in busy)) for j in range(4)] if busy else None
    say("RUN", n, i, C[k - 1] if k else "2026.12.14", "rc", rc, "all losses", r.get("loss"), {x: r.get(x) for x in ("ms", "spread", "load_s", "peak", "ids_1", "error") if x in r}, "loss", (r.get("loss") or [])[:4], (r.get("loss") or [])[-1:], "clock mem temp watt", q)
    if rc: [say("  |", l[:240]) for l in text[-12:]]
    shutil.rmtree(d, ignore_errors = True); return r
# 2 vision losses: step 3 was 6.824 to 6.826 with 2026.12.14, 6.852 to 6.853 with the candidate
third = lambda k, fast = True: (run("vis", k, fast).get("loss") or [0, 0, 0])[2]
b = [third(N, False), third(N, False)]; a = [third(0), third(0)]; say("VISION step 3: 2026.12.14 with the load fix", a, "candidate", b)
if abs(st.mean(a) - st.mean(b)) > 3 * max(abs(a[0] - a[1]), abs(b[0] - b[1]), 1e-3):
    lo, hi = 0, N
    while hi - lo > 1:
        k = (lo + hi) // 2; v = third(k); new = abs(v - st.mean(b)) < abs(v - st.mean(a)); say("VISION commit", k, C[k - 1], v, "as the candidate" if new else "as 2026.12.14")
        if new: hi = k
        else: lo = k
    say("VISION FIRST COMMIT WITH THE NEW LOSS", hi, C[hi - 1])
else: say("VISION: no difference between 2026.12.14 with the load fix and the candidate: the load fix itself, or noise")
say("BISECTDONE"); sys.exit(0)
