#!/usr/bin/env python3
"""Windows gfx1151: real bitsandbytes against Unsloth's own kernels, one group of the job list. Observes only; the base state is only identified."""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 2400); ap.add_argument("--group", default = "E")
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "checkout": str(ck), "group": a.group, "runs": {}}
def save(): a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
work = Path(tempfile.mkdtemp(prefix = "wbnm_")); real = work / "real"
env = dict(os.environ, WBN_CORE = str(ck), PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
for k in list(env):
    if k.startswith("UNSLOTH_BNB_SHIM") or k == "UNSLOTH_LOAD_IN_8BIT_AUTO": env.pop(k)
p = subprocess.run([a.python, "-c", "import importlib.metadata as m, json; print(json.dumps({n: next((d.version for d in m.distributions(name = n)), None) for n in ('bitsandbytes','torch','transformers','triton-windows','diffusers','peft','trl')}))"], capture_output = True, text = True); obs["installed"] = p.stdout.strip()
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError as e: obs["real_install"] = repr(e); continue
    obs["real_install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
G = {"A": "^s8_(q17|l1)_", "B": "^(s8_moe|ck|ie)_", "C": "^(s4|op)_", "D": "^(vi|em|df)", "E": "^(ck_|em|s4_moe_ours)"}[a.group]
jobs = [j for j in json.loads((HERE / "wbn_jobs.json").read_text(encoding = "utf-8"))["jobs"] if re.search(G, j["id"])]
RES = work / "res"; RES.mkdir()
for j in jobs:
    arm = "win" if j["arm"] in ("ours", "auto") and not j.get("env") else j["arm"]
    out = RES / f"{j['id']}.json"; log = RES / f"{j['id']}.log"; t = time.time()
    e = {**env, **j.get("env", {}), "PYTHONPATH": os.pathsep.join([str(ck), str(real)]), "UNSLOTH_COMPILE_LOCATION": str(work / ("cc_" + j["id"]))}
    with open(log, "w", encoding = "utf-8") as f:
        try: rc = subprocess.run([a.python, str(HERE / "arm.py"), j["scenario"], arm, str(out), *[x.replace("@RES", RES.as_posix()) for x in j["args"]]], stdout = f, stderr = subprocess.STDOUT, env = e, cwd = str(work), timeout = a.timeout).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    r = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}
    obs["runs"][j["id"]] = {"rc": rc, "sec": round(time.time() - t), "r": r, "tail": log.read_text(encoding = "utf-8", errors = "replace")[-1800:] if rc else ""}; save()
    for d in j.get("clean", []): shutil.rmtree(RES / "work" / d, ignore_errors = True)
shutil.rmtree(work, ignore_errors = True); save()
