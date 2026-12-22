#!/usr/bin/env python3
"""stable-diffusion.cpp on a 16-core Zen 5: fork master (+ PR 150) against the newest upstream, CPU only, base state only."""
import argparse, json, os, shutil, subprocess, sys, traceback, venv
from pathlib import Path
ME = Path(__file__).resolve().parent
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state}
    if a.state != "base": rec["note"] = "all work is in the base state"; out.write_text(json.dumps(rec)); return 0
    W = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "strixvs"; W.mkdir(parents=True, exist_ok=True); env = dict({k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}, JOBDIR=str(W), LIMIT_MIN="35", HF_HOME=str(W / "hf"))
    try:
        v = W / "venv"
        if shutil.which("uv"): subprocess.run(["uv", "venv", "-q", str(v)], check=True); pip = ["uv", "pip", "install", "-q", "--python", str(v / "bin/python")]
        else: venv.create(v, with_pip=True); pip = [str(v / "bin/python"), "-m", "pip", "install", "-q"]
        subprocess.run(pip + ["cmake<4", "ninja", "huggingface_hub", "numpy", "pillow"], check=True); env["PATH"] = f"{v/'bin'}:" + env["PATH"]; log = open(out.parent / "strixvs.log", "w")
        for c in (["build"], ["run", "zimage", "8"], ["run", "qwen21", "8"], ["run", "klein", "16"]):
            r = subprocess.run([str(v / "bin/python"), "-u", str(ME / "vs_up.py"), *c], cwd=W, env=env, stdout=log, stderr=subprocess.STDOUT); rec.setdefault("rc", {})["_".join(c)] = r.returncode
            if r.returncode and c == ["build"]: rec["error"] = (out.parent / "strixvs.log").read_text()[-1500:]; break
        log.close(); rec["sum"] = [x for x in (out.parent / "strixvs.log").read_text().splitlines() if x.startswith("Z ")]; shutil.copy(W / "art/results.jsonl", out.parent)
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    out.write_text(json.dumps(rec, indent=1)); return 0
sys.exit(main())
