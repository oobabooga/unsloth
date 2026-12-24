"""python drive.py BASE HEAD OUT: bf16 rounding, then seeds, every arm in its own process with an empty MIOpen user cache."""
import os, re, subprocess, sys, time
base, head, out = (os.path.abspath(p) for p in sys.argv[1:4]); here = os.path.dirname(os.path.abspath(__file__)); rc = 0
steps = os.environ.get("STEPS", "20")
keep = re.compile(r"^(SETUP|STEP|SFT|GEN|FAMILY|ACC|SEED)|Error|error:|Traceback|File \"")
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
arm("first_base", base, "sft_first.py", "first_base", "2", STACKS="1")
arm("second_head", head, "sft_first.py", "second_head", "2", STACKS="1")
fresh = os.path.join(out, "..", "fresh"); os.makedirs(fresh, exist_ok=True)
arm("head_fresh_home", head, "sft_first.py", "head_fresh_home", "2", STACKS="1", HOME=fresh, XDG_CACHE_HOME=fresh, TMPDIR=fresh)
arm("acc", head, "acc.py")
sys.exit(rc)
