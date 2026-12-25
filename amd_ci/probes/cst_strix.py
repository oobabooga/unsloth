"""cst_strix.py: first training step on native Windows, why a cached start still traces the backward again, empty caches for every run. Needs cst_train.py, cst_splt.py, cst_fast.patch beside it and git on PATH."""
import io, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
S = os.path.dirname(os.path.abspath(__file__)); H = os.path.abspath(sys.argv[1]); py = sys.executable; T0 = time.time(); ROWS = []
A, B = "121890197cd7f9605a36e09fe76b5733ce35c666", "e56939bd53b3f35dbd3852d2590745dad846727f"
def build():
    for arm in ("main", "fake"):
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
            probe = "fake_tensor_kinds.py"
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
    code = {}
    for d, _, files in os.walk(os.path.join(h, "i")):
        for n in files:
            if n.endswith(".py"):   # the graph's running number and the paths in it do not count
                t = open(os.path.join(d, n), encoding = "utf-8", errors = "replace").read()
                t = re.sub(r"(?m)^#.*$", "", t).replace(h.replace("\\", "\\\\"), "").replace(h, "").replace(h.replace("\\", "/"), "")
                code[hashlib.sha256(t.encode()).hexdigest()[:10]] = len(t)
    print(f"CODE {tag} files {len(code)} set {hashlib.sha256(' '.join(sorted(code)).encode()).hexdigest()[:12]} | {' '.join(sorted(code))}", flush = True)
    if rc: print("\n".join(tail), flush = True)
    return rc
if __name__ == "__main__":
    os.makedirs(H, exist_ok = True); build(); print("CPUS", os.cpu_count(), py, flush = True)
    G = "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"; print("PYTHON", sys.version.split()[0], flush = True)
    if run("main_cold0", G, "main", SPLT_HZ = "0"): sys.exit("FIRST RUN FAILED")
    for tag, arm in (("fake_cold0", "fake"), ("main_cold1", "main"), ("fake_cold1", "fake")): run(tag, G, arm, SPLT_HZ = "0")
    for n in range(10):
        for arm in (("main", "fake") if n % 2 else ("fake", "main")): run(f"{arm}_warm{n}", G, arm, fresh = False, SPLT_HZ = "0")
    print("ALLDONE", round(time.time() - T0), flush = True)
