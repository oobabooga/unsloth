#!/usr/bin/env python3
"""Rehearsal of the RTX 5090 bundle bz on AMD Windows, with exactly the files that are sent. Only whether every script runs to its end and tests what it is for; the times mean nothing for the RTX 5090."""
import argparse, json, os, shutil, subprocess as sp, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "bz"; p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); r = {"state": a.state, "steps": []}; W = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "bz"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; env.update(HF_HOME = str(W / "hf"), PYTHONUTF8 = "1", PYTHONUNBUFFERED = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
def step(name, folder, *cmd, limit = 40, **more):
    t = time.time()
    try: q = sp.run([sys.executable, "-u", *cmd], cwd = W / folder, env = {**env, **more}, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 60 * limit); rc, text = q.returncode, q.stdout + "\n--- stderr\n" + q.stderr[-3000:]
    except sp.TimeoutExpired as e: rc, text = "timeout", str(e.stdout)[-6000:]
    r["steps"].append({"name": name, "rc": rc, "min": round((time.time() - t) / 60, 1), "text": text[-60000:]}); out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); print("STEP", name, rc, r["steps"][-1]["min"], "min\n", text[-5000:], flush = True); return rc
if a.state == "head":
    shutil.rmtree(W, ignore_errors = True); shutil.copytree(H, W)
    r["uninstall"] = sp.run(["uv", "pip", "uninstall", "--python", sys.executable, "unsloth-triton-helper"], capture_output = True, text = True).stderr[-300:]   # this runner's own install put it there
    if step("setup", "r21e", "sac3.py", "setup") == 0:
        step("helper", "r21e", "helper_check3.py"); step("fetch", "r21e", "sac3.py", "fetch"); step("sac3", "r21e", "sac3.py", "run", limit = 60, BUDGET_MIN = "50")
        for f in (W / "r21e" / "out").glob("*.log"): shutil.copy(f, out.with_name("sac3_" + f.name))
    for n, d in enumerate("aab"): step(f"micro{n}", "r21y", "micro.py", str(W / "r21y" / d), **({"CUDA_BINARY_LOADER_THREAD_COUNT": "8"} if d == "b" else {}))
    sp.run("git clone -q --filter=blob:none https://github.com/unslothai/unsloth tree && git -C tree checkout -q b9e1bf0be23bf50774a0fd88efcaa99e4789e3e8 && git -C tree apply ../r22r.patch", shell = True, cwd = W / "r22r")
    step("r22r", "r22r", "job.py", limit = 45, ARMS = "X1,pM1,pA1,aS1,mA", R22R_STEPS = "2", W = str(W / "r22r"))
out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
