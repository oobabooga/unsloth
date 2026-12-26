#!/usr/bin/env python3
import argparse, json, os, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
obs = {"r": []}
if a.state != "head": obs["_skipped"] = ["both trees run in the head state"]
else:
    trees = {"head": Path(a.checkout), "base": Path(a.checkout).parent / "base"}
    arm = str(Path(__file__).with_name("fp4_arm.py"))
    plan = [(n, "train", f) for f in ("mxfp4", "nvfp4") for n in ("base", "head", "head", "base", "base", "head")] + [(n, "kernel", "nvfp4") for n in ("base", "head", "head", "base")]
    for n, mode, f in plan:
        env = dict(os.environ, ARM=n, FP4_MODEL="unsloth/Qwen3-0.6B", UNSLOTH_LORA_BASE_INT8="0", PYTHONPATH=str(trees[n]))
        p = subprocess.run([sys.executable, arm, "0", "arm", mode, f], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        res = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        ok = f"tree {trees[n]}/" in p.stdout
        obs["r"].append(dict(arm=n, ok=ok, res=json.loads(res[-1][7:]) if res else p.stdout[-1500:]))
        print(n, mode, f, ok, res[-1][:600] if res else p.stdout[-1500:], file=sys.stderr, flush=True)
a.out.write_text(json.dumps(obs, indent=1))
