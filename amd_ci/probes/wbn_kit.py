#!/usr/bin/env python3
"""Windows gfx1151: the check list for a PC with an application control policy, run as written there. Observes only."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 6000)
a = ap.parse_args(); obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
work = Path(tempfile.mkdtemp(prefix = "wbnk_")); env = dict(os.environ, UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8")
p = subprocess.run([a.python, str(Path(__file__).resolve().parent / "wbn_strix_kit.py"), str(Path(a.checkout).resolve()), str(work)], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, timeout = a.timeout)
obs["printed"] = p.stdout[-4000:]; obs["err"] = p.stderr[-2000:]
if (work / "strix.json").exists(): obs.update(json.loads((work / "strix.json").read_text(encoding = "utf-8")))
for k, r in obs["runs"].items():
    if r["rc"] or not r["result"].get("ok"): r["tail"] = (work / f"{k}.log").read_text(encoding = "utf-8", errors = "replace")[-2500:]
    else: r["lines"] = [l for l in (work / f"{k}.log").read_text(encoding = "utf-8", errors = "replace").splitlines() if "Triton" in l][:4]
save(); shutil.rmtree(work, ignore_errors = True)
