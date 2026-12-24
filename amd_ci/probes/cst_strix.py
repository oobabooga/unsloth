"""cst_strix.py: first training step on native Windows, main against the branch that compiles kernels on threads, empty caches for every run. Needs cst_train.py, cst_splt.py, cst_thr.patch beside it and git on PATH."""
import io, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
S = os.path.dirname(os.path.abspath(__file__)); H = os.path.abspath(sys.argv[1]); py = sys.executable; T0 = time.time(); ROWS = []
A, B = "f59595edea3eba5e49a6656a0a0327085f960c89", "2fe9fd9c95099e22f18044f69296d349bc2f43ee"
def build():
    for arm in ("main", "thr"):
        d = os.path.join(H, "src_" + arm)
        if os.path.isdir(d): shutil.rmtree(d)
        os.makedirs(d)
        for repo, sha, keep in (("unsloth", A, ("unsloth/",)), ("unsloth-zoo", B, ("unsloth_zoo/", "unsloth_zoo_downloads/"))):
            z = os.path.join(H, repo + ".zip")
            if not os.path.exists(z): urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/{repo}/zip/{sha}", z)
            with zipfile.ZipFile(z) as f:
                for n in f.namelist():
                    r = n.split("/", 1)[1]
                    if r.startswith(keep) and not n.endswith("/"):
                        o = os.path.join(d, r); os.makedirs(os.path.dirname(o), exist_ok = True); open(o, "wb").write(f.read(n))
        if arm != "main":
            r = subprocess.run(["git", "apply", "--ignore-whitespace", "--include=unsloth_zoo/*", os.path.join(S, f"cst_{arm}.patch")], cwd = d, capture_output = True, text = True)
            probe = "inductor_thread_compile.py" if arm == "thr" else "faster_tracing.py"
            if r.returncode or not os.path.exists(os.path.join(d, "unsloth_zoo", probe)): sys.exit("PATCH FAILED " + arm + r.stderr)
def run(tag, model, arm, fresh = True, limit = 1500, **env):
    h = os.path.join(H, "home_" + tag.split("_")[0]); fresh and shutil.rmtree(h, ignore_errors = True); os.makedirs(os.path.join(h, "work"), exist_ok = True)
    e = dict(os.environ, PYTHONPATH = os.path.join(H, "src_" + arm) + os.pathsep + S, TORCHINDUCTOR_CACHE_DIR = os.path.join(h, "i"), TRITON_CACHE_DIR = os.path.join(h, "t"), SPLT_OUT = os.path.join(H, f"splt_{tag}.json"), UNSLOTH_DISABLE_STATISTICS = "1", TOKENIZERS_PARALLELISM = "false", PYTHONUTF8 = "1", PYTHONUNBUFFERED = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONSAFEPATH = "1", UNSLOTH_COMPILE_LOCATION = os.path.join(h, "cc"), **env)
    for k in ("TORCHINDUCTOR_COMPILE_THREADS", "UNSLOTH_COMPILE_THREADS"): env.get(k) or e.pop(k, None)
    t = time.time(); tail = []
    with open(os.path.join(H, tag + ".log"), "w", encoding = "utf-8") as log:
        p = subprocess.Popen([py, "-u", os.path.join(S, "cst_train.py"), model, tag, "14"], cwd = os.path.join(h, "work"), env = e, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace"); k = threading.Timer(limit, p.kill); k.start()
        for line in p.stdout:
            log.write(line); tail = (tail + [line.rstrip()[:300]])[-20:]
            if (re.match(r"(ENV|TRAIN|SPLT) ", line) or re.search(r"(?i)4551|policy|refused|triton is off|own kernels", line)): print(f"[{time.time() - t:6.1f}] {tag} {line.rstrip()[:2500]}", flush = True)
    rc = p.wait(); k.cancel()
    import hashlib
    names = sorted(os.listdir(os.path.join(h, "t"))) if os.path.isdir(os.path.join(h, "t")) else []   # Triton's folders are named by the hash of source, options and target
    print(f"CELL {tag} rc={rc} {time.time() - t:.0f}s kernels {len(names)} set {hashlib.sha256(' '.join(names).encode()).hexdigest()[:12]}", flush = True)
    if rc: print("\n".join(tail), flush = True)
    return rc
if __name__ == "__main__":
    os.makedirs(H, exist_ok = True); build(); print("CPUS", os.cpu_count(), py, flush = True)
    Q, G = "unsloth/Qwen3-0.6B-unsloth-bnb-4bit", "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"
    if run("q_first", Q, "main"): sys.exit("FIRST RUN FAILED")   # stops at once when the environment is wrong
    for x, m in (("q", Q), ("g", G)):
        if x == "g": run("g_first", m, "main")
        for n, arm in enumerate(("main", "thr", "thr", "main")): run(f"{x}_{arm}{n}", m, arm)
        run(f"{x}_warm", m, "main", fresh = False)
    for n in (4, 8): run(f"q_thr_only{n}", Q, "thr", UNSLOTH_THREADED_KERNEL_COMPILE = str(n))
    print("ALLDONE", round(time.time() - T0), flush = True)
