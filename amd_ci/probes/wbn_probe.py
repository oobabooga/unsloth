#!/usr/bin/env python3
"""Windows without bitsandbytes on a real gfx1151 card: what the installer left, 4-bit / 8-bit training, image models. Observes only."""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent
work = Path(tempfile.mkdtemp(prefix = f"wbn_{a.state}_")); obs = {"state": a.state, "checkout": str(ck), "runs": {}}
env = dict(os.environ, PYTHONPATH = str(ck), WBN_CORE = str(ck), PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
for k in list(env):
    if k.startswith("UNSLOTH_BNB_SHIM") or k == "UNSLOTH_LOAD_IN_8BIT_AUTO": env.pop(k)
def save(): a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
def py(code, **kw): 
    p = subprocess.run([a.python, "-c", code], capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 600, env = env, **kw); return (p.stdout.strip().splitlines() or [p.stderr[-600:]])[-1]
obs["installed"] = py("import importlib.metadata as m, json; print(json.dumps({n: next((d.version for d in m.distributions(name = n)), None) for n in ('bitsandbytes','torch','transformers','triton-windows','unsloth','diffusers','peft','trl')}))"); save()
real = work / "real"
def cell(id, scenario, arm, *args, extra = None, script = "wbn_arm.py"):
    out = work / f"{id}.json"; t = time.time(); log = work / f"{id}.log"
    with open(log, "w", encoding = "utf-8") as f:
        try: rc = subprocess.run([a.python, str(HERE / script), scenario, arm, str(out), *args], stdout = f, stderr = subprocess.STDOUT, env = {**env, **(extra or {})}, cwd = str(work), timeout = a.timeout).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    r = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}
    r.pop("tb", None) if r.get("ok") else None
    obs["runs"][id] = {"rc": rc, "sec": round(time.time() - t), "r": r, "tail": log.read_text(encoding = "utf-8", errors = "replace")[-1500:] if rc else ""}; save()
M = "model=unsloth/Qwen3-0.6B"
cell("w8", "sft", "win", M, "bits=8", "steps=20", "save=1", "len=512")
cell("wd", "diffusers", "win")
if a.state == "head":
    cell("w4", "sft", "win", M, "bits=4", "steps=20", "save=1", "len=512"); cell("w4b", "sft", "win", M, "bits=4", "steps=20", "save=0", "len=512")
    cell("w4pre", "sft", "win", "model=unsloth/Llama-3.2-1B-Instruct-unsloth-bnb-4bit", "steps=12", "save=0")
    cell("wlion", "optim", "win", M, "optim=lion_8bit"); cell("wpaged", "optim", "win", M, "optim=paged_adamw_8bit")
    p = subprocess.run([a.python, "-m", "pip", "install", "-q", "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    if p.returncode: p = subprocess.run(["uv", "pip", "install", "--python", a.python, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    obs["real_install"] = [p.returncode, p.stderr[-400:]]; save()
    x = {"PYTHONPATH": os.pathsep.join([str(ck), str(real)])}
    cell("r8", "sft", "real", M, "bits=8", "steps=20", "save=0", "len=512", extra = x); cell("r8b", "sft", "real", M, "bits=8", "steps=20", "save=0", "len=512", extra = x)
    cell("r4", "sft", "real", M, "bits=4", "steps=20", "save=0", "len=512", extra = x); cell("rd", "diffusers", "real", extra = x)
    cell("wign", "sft", "win", M, "bits=4", "steps=3", "save=0", "len=512", extra = x)  # package present: must be ignored
save()
