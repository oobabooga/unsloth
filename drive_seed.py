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
arm("acc", head, "acc.py")
arm("family", head, "family.py", "Qwen3_5", "SmolVLM")
for s in "0123":
    for tag, tree in (("conv", base), ("matmul", head)) if s in "02" else (("matmul", head), ("conv", base)): arm(tag + s, tree, "sft_seed.py", tag, steps, s, CACHE=tag)
arm("conv0_repeat", base, "sft_seed.py", "conv", steps, "0", CACHE="conv")
for s in "0123": arm("imm" + s, base, "sft_seed.py", "conv_imm", steps, s, CACHE="imm")
sys.exit(rc)
