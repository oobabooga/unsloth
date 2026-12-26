#!/usr/bin/env python3
"""Probe: does a new LoRA strength on a loaded LTX-2.5 GGUF load the model again, and are the clips a fresh load's?"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
work = a.out.parent / f"clips_{a.state}"
work.mkdir(parents = True, exist_ok = True)
plan = "beside" if a.state == "head" else "quick"
env = dict(os.environ, STUDIO_BACKEND = str(a.checkout / "studio" / "backend"))
env["UNSLOTH_STUDIO_HOME"] = str(Path(os.environ.get("RUNNER_TEMP", "/tmp")) / f"home_{a.state}")
script = Path(__file__).with_name("r26545_real_run.py")
rows = work / "rows.json"
code = subprocess.run(
    [sys.executable, str(script), "--plan", plan, "--size", "768x512", "--out", str(work), "--out-json", str(rows)], env = env
).returncode
got = json.loads(rows.read_text()) if rows.exists() else {"rows": [], "fail": ["no result"]}
a.out.write_text(json.dumps({"state": a.state, "plan": plan, "code": code, **got}))
