#!/usr/bin/env python3
"""Rehearsal of part 2 of the RTX 5090 bundle bz on AMD Windows, with exactly the files that are sent: model fetched one file after the other, then every start offline. Only whether it runs to its end; the times mean nothing for the RTX 5090."""
import argparse, json, os, shutil, subprocess as sp, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "bzr"; p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); r = {"state": a.state, "steps": []}; W = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "bzr"; D = W / "r22r"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "PYTHONPATH")}; env.update(HF_HOME = str(W / "hf"), PYTHONUTF8 = "1", PYTHONUNBUFFERED = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
HUB = """import os, sys
sys.path.insert(0, os.getcwd()); import job
from huggingface_hub import HfApi, get_hf_file_metadata, get_session, hf_hub_url
print("HF_ENDPOINT set:", "yes" if os.environ.get("HF_ENDPOINT") else "no", "| a proxy variable set:", "yes" if any(os.environ.get(k) or os.environ.get(k.lower()) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")) else "no")
print("model_info sha", HfApi(token=False).model_info(job.KLEIN).sha)
seen = {}
for f in job.FILES:
    u = hf_hub_url(job.KLEIN, f, revision="main")
    try: c = get_hf_file_metadata(u, token=False).commit_hash
    except Exception as e: c = type(e).__name__
    try: h = get_session().head(u, follow_redirects=False).headers; h = "age " + str(h.get("age")) + " x-cache " + str(h.get("x-cache")) + " cache-control " + str(h.get("cache-control"))
    except Exception as e: h = type(e).__name__
    seen[c] = seen.get(c, 0) + 1; print("HUB main ->", c, f, "|", h)
print("HUB COMMITS", seen)
"""
def step(name, *cmd, limit = 40, **more):
    t = time.time()
    try: q = sp.run([str(c) for c in cmd], cwd = D, env = {**env, **more}, stdout = sp.PIPE, stderr = sp.STDOUT, text = True, encoding = "utf-8", errors = "replace", timeout = 60 * limit); rc, text = q.returncode, q.stdout
    except sp.TimeoutExpired as e: rc, text = "timeout", (e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else str(e.stdout))[-6000:]
    r["steps"].append({"name": name, "rc": rc, "min": round((time.time() - t) / 60, 1), "text": text[-60000:]}); out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); print("STEP", name, rc, r["steps"][-1]["min"], "min\n", text[-9000:], flush = True); return rc
if a.state == "head":
    shutil.rmtree(W, ignore_errors = True); shutil.copytree(H, W); PY = sys.executable
    step("clone", "git", "clone", "-q", "--filter=blob:none", "https://github.com/unslothai/unsloth", "tree"); step("checkout", "git", "-C", "tree", "checkout", "-q", "b9e1bf0be23bf50774a0fd88efcaa99e4789e3e8"); step("apply", "git", "-C", "tree", "apply", "../r22r.patch")
    step("missing", PY, "-u", "job.py")                       # empty cache: must stop with rc 3, no download
    step("hub", PY, "-c", HUB, limit = 5); step("get", PY, "-u", "job.py", "files", "get", limit = 60); step("hub2", PY, "-c", HUB, limit = 5)
    more = dict(ARMS = "X1,pM1,pA1,aM1,aA1,aG1,aS1,mM,mA", R22R_STEPS = "2")
    if step("r22r", PY, "-u", "job.py", limit = 60, **more) != 0: step("online", PY, "-u", "job.py", limit = 30, ARMS = "X1", R22R_STEPS = "2", R22R_ONLINE = "1")
    refs = W / "hf" / "hub" / "models--unsloth--flux-3-image-klein-FP8" / "refs"; r["refs"] = sorted(f.name for f in refs.glob("*")) if refs.is_dir() else []
    for f in (D / "out").glob("*.log"): shutil.copy(f, out.with_name("r22r_" + f.name))
    shutil.rmtree(W / "hf", ignore_errors = True)
out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
