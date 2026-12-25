#!/usr/bin/env python3
import argparse, json, os, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
obs = {"runs": {}}
if a.state == "merge":
    obs["_skipped"] = ["merge"]
else:
    arm = str(Path(__file__).with_name("fp4_arm.py"))
    jobs = [("kernel", "mxfp4"), ("kernel", "nvfp4"), ("train", "mxfp4"), ("train", "nvfp4")] + ([("train", "bf16")] if a.state == "head" else [])
    for mode, fmt in jobs:
        env = dict(os.environ, ARM=a.state, FP4_MODEL="unsloth/Qwen3-0.6B", UNSLOTH_LORA_BASE_INT8="0", PYTHONPATH=a.checkout)
        try:
            p = subprocess.run([sys.executable, arm, "0", "arm", mode, fmt], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200)
            out, rc = p.stdout, p.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = str(e.stdout), "timeout"
        res = [l for l in out.splitlines() if l.startswith("RESULT ")]
        obs["runs"][f"{mode}_{fmt}"] = dict(rc=rc, tree=[l for l in out.splitlines() if l.startswith("tree")], result=json.loads(res[-1][7:]) if res else None, tail=out[-1500:] if not res else "")
        print(a.state, mode, fmt, rc, res[-1] if res else out[-3000:], file=sys.stderr, flush=True)
a.out.write_text(json.dumps(obs, indent=1))
