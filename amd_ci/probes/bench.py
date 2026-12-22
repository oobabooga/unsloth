# Parent: installs, prints the CPU, runs the arms in ARMS (";"-separated "name|ENV=V,ENV=V|child args") one at a time.
import glob, json, os, platform, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(os.environ.get("BENCH_OUT", H), "res"); os.makedirs(O, exist_ok=True)
def sh(c, **k): return subprocess.run(c, capture_output=True, text=True, **k)
def info():
    import torch
    d = {"platform": platform.platform(), "cpu_count": os.cpu_count(), "torch": torch.__version__,
         "cap": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads()}
    if sys.platform.startswith("linux"):
        t = open("/proc/cpuinfo").read(); d["model"] = [l.split(":")[1].strip() for l in t.splitlines() if l.startswith("model name")][:1]
        fl = next((l for l in t.splitlines() if l.startswith("flags")), "").split()
        d["flags"] = [f for f in fl if f.startswith(("avx", "amx", "fma"))]
        d["mem"] = open("/proc/meminfo").read().split("\n")[:3]
        for f in ("enabled", "defrag"):
            try: d["thp_" + f] = open("/sys/kernel/mm/transparent_hugepage/" + f).read().strip()
            except OSError as e: d["thp_" + f] = str(e)
        d["lscpu"] = sh(["lscpu"]).stdout[:2500]
    print("INFO", json.dumps(d), flush=True); json.dump(d, open(os.path.join(O, "info.json"), "w"))
if os.environ.get("BENCH_INSTALL", "1") == "1":
    t = time.time(); pip = [sys.executable, "-m", "pip", "install", "-q"]
    if sh([sys.executable, "-c", "import torch"]).returncode:
        r = sh(pip + ["torch==2.14.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"]); print("torch", r.returncode, r.stderr[-800:], flush=True)
    for a in (["transformers==5.27.1", "trl==1.20.0", "peft==0.20.0", "accelerate", "datasets", "bitsandbytes", "psutil", "packaging", "requests", "pydantic", "tyro", "rich", "sentencepiece", "protobuf", "hf_transfer", "triton", "diffusers", "nest_asyncio", "pyyaml", "structlog"],
              ["--no-deps", os.environ.get("ZOO_SPEC", "git+https://github.com/unslothai/unsloth-zoo.git@d4e3990e")],
              ["--no-deps", os.environ.get("CORE_SPEC", "git+https://github.com/unslothai/unsloth.git@641bb28b15")]):
        r = sh(pip + a); print("pip", a[:3], r.returncode, r.stderr[-1500:], flush=True)
        if r.returncode:
            for x in a if a[0] != "--no-deps" else []: print(x, sh(pip + [x]).returncode, flush=True)
    print("install_s", time.time() - t, flush=True)
def alt():
    """One zoo copy per *.patch beside this file: arms pick it with PYTHONPATH={ALT}/name."""
    import shutil, importlib.util
    src = os.path.dirname(importlib.util.find_spec("unsloth_zoo").origin)
    root = os.path.join(os.path.abspath(O), "..", "alt")
    for f in ["base"] + sorted(glob.glob(os.path.join(H, "*.patch"))):
        n = os.path.basename(f).replace(".patch", ""); d = os.path.join(root, n)
        shutil.copytree(src, os.path.join(d, "unsloth_zoo"), dirs_exist_ok=True)
        if f != "base":
            r = sh(["git", "apply", "-p1", "--include=unsloth_zoo/*", f], cwd=d, env=dict(os.environ, GIT_CEILING_DIRECTORIES=root))
            same = open(os.path.join(d, "unsloth_zoo/cpu/ops.py"), encoding="utf-8").read() + open(os.path.join(d, "unsloth_zoo/cpu/trainer.py"), encoding="utf-8").read() == open(os.path.join(src, "cpu/ops.py"), encoding="utf-8").read() + open(os.path.join(src, "cpu/trainer.py"), encoding="utf-8").read()
            print("ALT", n, "rc", r.returncode, "changed", not same, r.stderr[-300:], flush=True)
    return os.path.abspath(root)
info()
ALT = alt()
import psutil
LOG_, PHYS = os.cpu_count(), psutil.cpu_count(logical=False) or os.cpu_count()
bad = 0
for arm in [x for x in os.environ["ARMS"].split(";") if x.strip()]:
    name, env, args = (arm.strip().split("|") + ["", ""])[:3]
    e = dict(os.environ); e.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1"); e["TQDM_DISABLE"] = "1"; e["PYTHONUTF8"] = "1"; e["CUDA_VISIBLE_DEVICES"] = ""; e["HIP_VISIBLE_DEVICES"] = "-1"
    for kv in env.split(","):
        if "=" in kv: k, v = kv.split("=", 1); e[k] = v
    e = {k: v.replace("{ALT}", ALT).replace("{LOGICAL}", str(LOG_)).replace("{PHYS}", str(PHYS)).replace("{HALF}", str(max(1, PHYS // 2))) for k, v in e.items()}
    if args.startswith("RUN "):
        r = sh([sys.executable, os.path.join(H, args.split()[1]), *args.split()[2:]], env=e); print("RUN", name, r.returncode, r.stdout[-20000:], r.stderr[-1500:], flush=True)
        open(os.path.join(O, name + ".txt"), "w").write(r.stdout); continue
    out = os.path.join(O, name + ".json"); log = os.path.join(O, name + ".log"); t = time.time()
    with open(log, "w") as f:
        try: rc = subprocess.run([sys.executable, os.path.join(H, "child.py"), "--out", out, *args.split()], env=e, stdout=f, stderr=subprocess.STDOUT, timeout=int(e.get("ARM_TIMEOUT", "1500"))).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    txt = open(log, errors="replace").read()
    if os.path.exists(out):
        r = json.load(open(out)); r.pop("profile", None)
        print("RES", name, "step", round(r["step_med"], 3), "wall", round(r["wall_s"], 1), "first", round(r["first_step_done_s"], 1), "rss", round(r["peak_rss_gb"], 2), "priv", round(r["peak_private_gb"], 2), "thr", r["threads"], r["autocast"], r["optimizer"], "loss", r["losses"][-1], flush=True)
        print("RESJSON", name, json.dumps(r), flush=True)
    else:
        bad += 1; print("FAILED", name, rc, round(time.time() - t), txt[-2500:], flush=True)
    print("\n".join("  | " + l[:220] for l in txt.splitlines() if "Unsloth (CPU)" in l or "Unsloth:" in l)[:3000], flush=True)
if len(glob.glob(O + "/*.json")) < 2: sys.exit(1)
print("DONE failed_arms =", bad, flush=True)
