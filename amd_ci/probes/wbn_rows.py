#!/usr/bin/env python3
"""Exclusive: the one pass 4-bit linear against the installed package and dequantize + matmul on one card; peak memory of the vision case."""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 2400)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
work = Path(tempfile.mkdtemp(prefix = "wbnr_")); real = work / "real"
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM") and k != "UNSLOTH_LOAD_IN_8BIT_AUTO"}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck), str(real)]), UNSLOTH_NF4_ROWS_CACHE_DIR = str(work / "co"))
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError as e: obs["real_install"] = repr(e); continue
    obs["real_install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
def run(name, args, **extra):
    out = work / f"{name}.json"; log = work / f"{name}.log"; t = time.time()
    with open(log, "w", encoding = "utf-8") as f:
        try: rc = subprocess.run([a.python, *map(str, args), *([] if "@" not in args else [])], stdout = f, stderr = subprocess.STDOUT, env = {**env, **extra}, cwd = str(work), timeout = a.timeout).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    r = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}
    obs["runs"][name] = {"rc": rc, "sec": round(time.time() - t), "r": r}
    if rc: obs["runs"][name]["tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-3000:]
    save()
run("rows_ours", [HERE / "wbn_rows_arm.py", "ours", work / "rows_ours.json"]); run("rows_real", [HERE / "wbn_rows_arm.py", "real", work / "rows_real.json"])
for i, arm in enumerate(("real", "win", "win", "real")):
    for q in ("Qwen3-1.7B-unsloth-bnb-4bit", "Llama-3.2-1B-Instruct-bnb-4bit"): run(f"gen_{q[:5]}_{i}_{arm}", [HERE / "arm.py", "gen", arm, work / f"gen_{q[:5]}_{i}_{arm}.json", "model=unsloth/" + q, "bits=4", "lora=" + str(int(q[0] == "Q"))])
    run(f"vi4_{i}_{arm}", [HERE / "arm.py", "vision", arm, work / f"vi4_{i}_{arm}.json", "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4"])
    if i < 2: run(f"vi8_{i}_{arm}", [HERE / "arm.py", "vision", arm, work / f"vi8_{i}_{arm}.json", "model=unsloth/Qwen2-VL-2B-Instruct", "bits=8"])
shutil.rmtree(work, ignore_errors = True); save()
