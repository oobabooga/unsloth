#!/usr/bin/env python3
"""Exclusive: 4-bit training with the one pass kernel in the forward of layers that need gradients; training without Triton."""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 2400)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
work = Path(tempfile.mkdtemp(prefix = "wbng_")); real = work / "real"
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM") and k != "UNSLOTH_LOAD_IN_8BIT_AUTO"}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", WBN_CORE = str(ck), PYTHONPATH = os.pathsep.join([str(ck), str(real)]), UNSLOTH_NF4_ROWS_CACHE_DIR = str(work / "co"))
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError as e: obs["real_install"] = repr(e); continue
    obs["real_install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
def run(name, args, **extra):
    out = work / f"{name}.json"; log = work / f"{name}.log"; t = time.time()
    with open(log, "w", encoding = "utf-8") as f:
        try: rc = subprocess.run([a.python, *[str(out) if x == "@" else str(x) for x in args]], stdout = f, stderr = subprocess.STDOUT, env = {**env, **extra}, cwd = str(work), timeout = a.timeout).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    obs["runs"][name] = {"rc": rc, "sec": round(time.time() - t), "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}}
    if rc: obs["runs"][name]["tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-3000:]
    save()
run("noexe", [HERE / "hip_noexe.py", "@", ck])
for i, (arm, off) in enumerate((("real", 0), ("win", 0), ("win", 1), ("win", 1), ("win", 0), ("real", 0))): run(f"df_{i}_{arm}{'_dequant' if off else ''}", [HERE / "arm.py", "diffusers", arm, "@"], **({"UNSLOTH_NF4_ROWS_HIP": "0"} if off else {}))
S = ["model=unsloth/Llama-3.2-1B-Instruct-unsloth-bnb-4bit", "steps=15", "save=0"]
run("sft_real", [HERE / "arm.py", "sft", "real", "@", *S]); run("sft_win", [HERE / "arm.py", "sft", "win", "@", *S]); run("sft_win_notriton", [HERE / "arm.py", "sft", "win", "@", *S, "refuse=1"])
shutil.rmtree(work, ignore_errors = True); save()
