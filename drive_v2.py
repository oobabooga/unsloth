"""python drive.py BASE HEAD OUT: before / after / after / before, every arm in its own process with an empty MIOpen user cache."""
import os, re, subprocess, sys, time
base, head, out = (os.path.abspath(p) for p in sys.argv[1:4]); here = os.path.dirname(os.path.abspath(__file__)); rc = 0
steps = os.environ.get("STEPS", "20")
keep = re.compile(r"^(SETUP|STEP|SFT|GEN|FAMILY|ACC|G2|SEED)|Error|error:|Traceback|File \"")
def arm(tag, tree, *cmd, **env):
    global rc
    e = dict(os.environ, PYTHONUTF8="1", HF_HUB_DISABLE_PROGRESS_BARS="1", **env); [e.pop(k, None) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")]
    e["PYTHONPATH"] = os.pathsep.join([tree] + ([os.environ["ZOO"]] if os.environ.get("ZOO") else []) + [here])
    cache = env.get("CACHE", tag)
    for v, s in (("MIOPEN_USER_DB_PATH", "db"), ("MIOPEN_CUSTOM_CACHE_DIR", "cache")): e[v] = os.path.join(out, "..", "mi", cache, s); os.makedirs(e[v], exist_ok=True)
    print("==", tag, cmd, flush=True); t = time.time(); w = os.path.join(out, "work_" + tag); os.makedirs(w, exist_ok=True)
    with open(os.path.join(out, tag + ".log"), "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-u", os.path.join(here, cmd[0]), *cmd[1:]], cwd=w, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line); f.flush()
            if keep.search(line): print(line.rstrip()[:400], flush=True)
    r = p.wait(); rc = rc or r; print("== %s rc=%d %.0f s" % (tag, r, time.time() - t), flush=True)
arm("acc2", head, "acc2.py")
for std in ("0", "0.01"):
    f = lambda w: os.path.join(out, "..", "g_%s_%s.pt" % (w, std))
    for w in ("fp32", "conv", "matmul"): arm("g_%s_%s" % (w, std), head, "grads2.py", "run", w, std, f(w), CACHE="g")
    for w in ("conv", "matmul"): arm("cmp32_%s_%s" % (w, std), head, "grads2.py", "cmp", f("fp32"), f(w), "B %s: fp32 against %s" % (std, w))
arm("family", head, "family.py")
arm("before", base, "sft.py", "before", steps); arm("after1", head, "sft.py", "after1", steps); arm("after2", head, "sft.py", "after2", steps)
sys.exit(rc)
