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
TEXT = {}
def norm(t, h):   # running numbers, addresses, times and paths do not count
    for x in (h.replace("\\", "\\\\"), h, h.replace("\\", "/")): t = t.replace(x, "<HOME>")
    for x in (os.path.join(H, "src_main"), os.path.join(H, "src_fake")): t = t.replace(x.replace("\\", "\\\\"), "<SRC>").replace(x, "<SRC>").replace(x.replace("\\", "/"), "<SRC>")
    t = re.sub(r"0x[0-9a-fA-F]+", "0x", t); t = re.sub(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d[.,]\d+", "<T>", t); return re.sub(r"\b\d{9,}\b", "<ID>", t)
def snap(h, tl):
    import collections
    r = dict(wrapper = collections.Counter(), kernel = collections.Counter(), choice = {}, log = collections.Counter())
    for d, _, files in os.walk(os.path.join(h, "i")):
        for n in files:
            f = os.path.join(d, n)
            if n.endswith(".best_config"): r["choice"][n] = open(f, encoding = "utf-8", errors = "replace").read()
            elif n.endswith(".py"):
                t = norm(open(f, encoding = "utf-8", errors = "replace").read(), h); w = "AOT ID" in t[:3000]; t = re.sub(r"(?m)^# AOT ID.*$", "", t); r["wrapper" if w else "kernel"][t] += 1
    if os.path.exists(tl): r["log"] = collections.Counter(re.sub(r"^\S*\[?[A-Z]\d+ [\d:.]+ +\d+ ", "", x) for x in norm(open(tl, encoding = "utf-8", errors = "replace").read(), h).splitlines())
    return r
def diff(a, b):
    import difflib
    A_, B_ = TEXT[a], TEXT[b]
    for k in ("wrapper", "kernel", "log"):
        x, y = A_[k] - B_[k], B_[k] - A_[k]; print(f"DIFF {a} {b} {k}: total {sum(A_[k].values())}/{sum(B_[k].values())} only {sum(x.values())}/{sum(y.values())}", flush = True)
        if k == "log":
            for q, z in (("-", x), ("+", y)):
                for t in list(z)[:40]: print("DTXT", q, t[:260], flush = True)
        else:
            for t, u in list(zip(sorted(x), sorted(y)))[:3]:
                for l in list(difflib.unified_diff(t.splitlines(), u.splitlines(), lineterm = "", n = 0))[:40]: print("DTXT", l[:260], flush = True)
    x, y = A_["choice"], B_["choice"]; both = set(x) & set(y); bad = [k for k in both if strip(x[k]) != strip(y[k])]
    print(f"DIFF {a} {b} tuning choices: {len(x)}/{len(y)} same kernels {len(both)} other choice {len(bad)}", flush = True)
    for k in bad[:8]: print("DTXT", k[:40], x[k][:240], "|", y[k][:240], flush = True)
def strip(t):
    d = json.loads(t); return {k: v for k, v in d.items() if k not in ("extra_cached_hash", "triton_cache_hash", "measurement", "time")}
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
    TEXT[tag] = snap(h, os.path.join(H, tag + ".tl"))
    if rc: print("\n".join(tail), flush = True)
    return rc
if __name__ == "__main__":
    os.makedirs(H, exist_ok = True); build(); print("CPUS", os.cpu_count(), py, flush = True)
    G = "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"; print("PYTHON", sys.version.split()[0], flush = True)
    LOGS = "guards,recompiles,graph_breaks,aot_graphs,post_grad_graphs"
    def cold(tag, arm): return run(tag, G, arm, SPLT_HZ = "0", TORCH_LOGS = LOGS, TORCH_LOGS_OUT = os.path.join(H, tag + ".tl"))
    if cold("ma_cold", "main"): sys.exit("FIRST RUN FAILED")
    cold("mb_cold", "main"); cold("fa_cold", "fake")
    for a, b in (("ma_cold", "mb_cold"), ("ma_cold", "fa_cold"), ("mb_cold", "fa_cold")):
        try: diff(a, b)
        except Exception as e: print("DIFF failed", a, b, repr(e)[:300], flush = True)
    TEXT.clear()
    CELLS = [("mainOnMain", "main", "ma"), ("fakeOnMain", "fake", "ma"), ("mainOnFake", "main", "fa"), ("fakeOnFake", "fake", "fa")]   # who runs, whose tuning choices
    for tag, _, src in CELLS: shutil.copytree(os.path.join(H, "home_" + src), os.path.join(H, "home_" + tag))
    for n in range(9):
        for tag, arm, _ in CELLS[n % 4:] + CELLS[:n % 4]: run(f"{tag}_warm{n}", G, arm, fresh = False, SPLT_HZ = "0"); TEXT.clear()
    print("ALLDONE", round(time.time() - T0), flush = True)
