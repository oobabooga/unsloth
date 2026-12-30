"""drive.py PART : unsloth-zoo 2026.12.14 from PyPI (arm A) against the candidate (arm B), both with the public unsloth 2026.12.17, each cell in its own process.
PART t4 (two cards: two lanes, then DDP and FSDP2) | vllm (one card) | rtx30 | rtx50 | amd (on AMD CI the tool runs it twice: arm A in the base state, arm B in the head state)"""
import glob, json, os, queue, re, shutil, subprocess, sys, tempfile, threading, time
H = os.path.dirname(os.path.abspath(__file__)); PART = sys.argv[1]; ONLY = sys.argv[2] if len(sys.argv) > 2 else ""; FULL = open(H + "/SHA").read().strip(); T0 = time.time()
OUT = os.path.abspath(os.environ.get("TESTQ_OUT") or "out"); os.makedirs(OUT, exist_ok = True); W = tempfile.mkdtemp(prefix = "r15_"); S = os.pathsep; LOCK = threading.Lock(); BAD = []
def say(*a):
    with LOCK: print(*a, flush = True)
import torch
if not torch.cuda.is_available(): [compile(open(f, encoding = "utf-8").read(), f, "exec") for f in glob.glob(H + "/*.py")]; say("no card: rehearsal"); sys.exit(0)
N = torch.cuda.device_count(); AMD = torch.version.hip is not None; say("CARDS", N, torch.cuda.get_device_name(0), "torch", torch.__version__, sys.platform)
# ---- the pieces a user installs, each in a folder of its own
PIN = {"core": ["unsloth==2026.12.17"], "zooA": ["unsloth_zoo==2026.12.14"], "zooB": [f"https://github.com/unslothai/unsloth-zoo/archive/{FULL}.tar.gz"],
       "t527": ["transformers==5.27.1"], "t550": ["transformers==5.5.0", "tokenizers==0.22.2", "huggingface_hub==1.32.0", "httpx", "httpcore", "h11", "anyio", "sniffio", "idna", "certifi", "kernels==0.12.3"], "d527": ["trl==1.20.0"], "d550": ["trl==1.21.0"], "t554": ["transformers==5.5.4", "tokenizers==0.22.2", "huggingface_hub==1.32.0", "httpx", "httpcore", "h11", "anyio", "sniffio", "idna", "certifi", "kernels==0.12.3"], "d23": ["trl==0.23.1"], "dep43": ["datasets==4.3.0"],
       "dep": ["peft==0.22.0", "accelerate==1.16.0", "datasets==5.2.0", "structlog"] + ([] if AMD else ["bitsandbytes==0.51.0"])}
def pip():
    if subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output = True).returncode == 0: return [sys.executable, "-m", "pip", "install", "-q"]
    return ["uv", "pip", "install", "-q", "--python", sys.executable]
if os.path.exists(H + "/site.tgz"): shutil.unpack_archive(H + "/site.tgz", W)
else:
    P = pip()
    for k, v in PIN.items():
        if (PART == "vllm" and k in ("t550", "d550") or k in ("t554", "d23", "dep43")): continue
        r = subprocess.run([*P, "--no-deps", "--target", f"{W}/{k}", *v], capture_output = True, text = True)
        if r.returncode: say("PIP FAILED", k, r.stderr[-400:]); sys.exit(4)
f = f"{W}/zooB/unsloth_zoo/__init__.py"; t = open(f, encoding = "utf-8").read(); open(f, "w", encoding = "utf-8").write(re.sub(r'__version__ = "[^"]+"', '__version__ = "2026.12.15"', t))
LAY = {"527": ["t527", "d527"], "550": ["t550", "d550"], "522": ["d527"], "s554": ["t554", "d23", "dep43"], "s527": ["t527", "d23", "dep43"]}   # 522 = the environment's own transformers; s... = Studio's TRL and datasets
def env(arm, tf, card, name):
    e = dict(os.environ, ARM = f"{arm}_{tf}", PYTHONPATH = S.join([*(f"{W}/{x}" for x in ("core", "zoo" + arm, *LAY[tf], "dep")), *[x for x in os.environ.get("PYTHONPATH", "").split(S) if AMD and x and "unsloth" not in x]]), TORCHINDUCTOR_CACHE_DIR = f"{W}/ic_{arm}_{tf}", TRITON_CACHE_DIR = f"{W}/tc_{arm}", UNSLOTH_COMPILE_LOCATION = f"{W}/r_{name}/cc",
             UNSLOTH_DISABLE_STATISTICS = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", WANDB_DISABLED = "true", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUTF8 = "1", MOE_DIR = f"{W}/moe_{tf}")
    e.pop("UNSLOTH_IS_PRESENT", None)
    if not AMD: e["CUDA_VISIBLE_DEVICES"] = card
    return e
def run(cell, arm, tf, card = "0", rep = 1, cmd = None, limit = 1500, more = {}):
    if ONLY and tf != ONLY: return
    n = f"{cell}_{arm}_{tf}_{rep}"; d = f"{W}/r_{n}"; os.makedirs(d); log = f"{OUT}/{n}.log"; t = time.time()
    with open(log, "wb") as f:
        try: rc = subprocess.run(cmd or [sys.executable, "-u", H + "/cell.py", cell], cwd = d, env = {**env(arm, tf, card, n), **more}, stdout = f, stderr = subprocess.STDOUT, timeout = limit).returncode
        except subprocess.TimeoutExpired: rc = "TIME LIMIT"
    text = open(log, encoding = "utf-8", errors = "replace").read().splitlines(); say(f"[{time.time() - T0:5.0f}s] == {n} rc {rc} {time.time() - t:.0f} s"); [say(l[:2600]) for l in text if l.startswith(("REL ", "ARM G3", "RESULT two", "ENV ", "RESULT same", "MADE"))]
    if rc: BAD.append(n); [say("   |", l[:260]) for l in text[-(12 if arm == "B" else 5):]]
    shutil.rmtree(d, ignore_errors = True)
def g3(model, arm, tf, card = "0", mode = "auto"): run("g3" + ("s" if "270m" in model else "b"), arm, tf, card, cmd = [sys.executable, "-u", H + "/g3.py", model, mode])
def make(tf):
    e = dict(env("A", tf, "0", "make"), SMALL = "1"); d = f"{W}/moe_{tf}"; r = subprocess.run([sys.executable, H + ("/moe.py" if tf == "527" else "/moe3.py"), d, "medium"], env = e, capture_output = True, text = True, cwd = W); say((r.stdout + r.stderr[-900 if r.returncode else 0:])[-1200:] if r.returncode else r.stdout.strip()[-200:]); return r.returncode == 0
def lanes(jobs):   # jobs: functions of a card; two lanes on two cards
    q = queue.Queue(); [q.put(j) for j in jobs]
    def lane(c):
        while True:
            try: j = q.get_nowait()
            except queue.Empty: return
            try: j(c)
            except Exception as e: say("LANE", type(e).__name__, str(e)[:300]); BAD.append("lane")
    T = [threading.Thread(target = lane, args = (str(c),)) for c in range(max(1, min(2, N)))]; [t.start() for t in T]; [t.join() for t in T]
J = lambda cell, arm, tf, rep = 1: (lambda c: run(cell, arm, tf, c, rep))
G = lambda m, arm, tf, mode = "auto": (lambda c: g3("unsloth/gemma-3-" + m + "-it", arm, tf, c, mode))
M = {tf: PART in ("t4", "rtx30", "rtx50") and ONLY in ("", tf) and make(tf) for tf in ("527", "550")}
def quad(cell, tf = "527"):   # A B B A on the same card
    def f(c):
        for i, a in enumerate("ABBA", 1): run(cell, a, tf, c, i)
    return f
def pair(cell, tf = "550"):
    def f(c): [run(cell, a, tf, c) for a in "AB"]
    return f
if PART == "t4":
    lanes([quad("vis"), quad("sftq"), quad("sftl"), J("load", "B", "527"), J("load", "A", "527"), pair("save", "527"), G("270m", "A", "527"), G("270m", "B", "527"), G("1b", "A", "527"), G("1b", "B", "527"), pair("moe", "527"), pair("sftq"), pair("sftl"), pair("vis"), pair("save"), pair("moe"), G("270m", "A", "550"), G("270m", "B", "550"), J("load", "B", "550")])
    if N > 1:
        for mode in ("0", "1"):
            for c in ("sftq", "sftl"):
                for a in "AB": run(c, a, "527", "0,1", "fsdp2" if mode == "1" else "ddp", cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", H + "/cell.py", c], more = dict(UNSLOTH_FSDP2 = mode))
elif PART == "vllm":
    for i, a in enumerate("ABBA", 1): run("grpo", a, "527", "0", i)
    for a in "AB": run("two", a, "527", "0", cmd = [sys.executable, "-u", H + "/two.py", "main"])
elif PART in ("v36", "v34"):
    tf = "527" if PART == "v36" else "522"; E = lambda mode, a, i: run("eng" + mode, a, tf, "0", i, cmd = [sys.executable, "-u", H + "/eng.py", mode])
    for a in "BA": E("held", a, 1)
    for a in "AB": E("plain", a, 1)
    for i, a in enumerate("ABBA" if PART == "v36" else "BA", 1): run("grpo", a, tf, "0", i)
    for c in ("grpop", "grpov", "grpoc") if PART == "v36" else ("grpop", "grpoc"):
        for a in "BA": run(c, a, tf)
    if PART == "v36":
        for kind, t2 in (("sft", "s554"), ("grpo", "s527")):
            for a in "BA": run("studio_" + kind, a, t2, "0", cmd = [sys.executable, "-u", H + "/stu.py", kind])
elif PART in ("rtx30", "rtx50"):
    for c in ["sftq"] + (["sftl"] if PART == "rtx30" else ["vis"]): quad(c)("0")
    for m in ["270m", "1b"] if PART == "rtx30" else []: [g3(f"unsloth/gemma-3-{m}-it", a, "527", "0", "bf16") for a in "AB"]
    for c in ("moe", "save"): pair(c, "527")("0")
    for c in ["sftq"] + (["sftl", "moe", "save"] if PART == "rtx30" else ["vis", "moe", "save"]): pair(c)("0")
elif PART == "amd":
    a = "A" if os.environ.get("TESTQ_STATE") == "base" else "B"
    for c in ("sftq", "sftl", "vis", "save"): run(c, a, "527")
    for c in ("sftq", "vis", "save"): run(c, a, "550")
say("ENDED WITH AN ERROR:", BAD or "none"); say("R15DONE"); sys.exit(0 if not [b for b in BAD if "_B_" in b or b == "lane"] else 1)
