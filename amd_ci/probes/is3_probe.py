#!/usr/bin/env python3
"""Diagnostic probe for unsloth#22051 (fused CE path gives garbage / non-finite grads or a page fault on RDNA).
Runs only at the `head` state (base records `skipped`): is3_variants.py runs each variant (training cells on
Qwen3-0.6B bf16 LoRA like the report, and loss-path stress cells with a NaN allocator sentinel) in its own
subprocess, with the head checkout first on PYTHONPATH. JSON via --out; cell JSON / logs in <state>_artifacts/."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--variants", default = "")
    ap.add_argument("--steps", default = "30")
    ap.add_argument("--extra-env", default = "")
    args = ap.parse_args()
    args.out = args.out.resolve()
    obs: dict = {"state": args.state, "checkout": args.checkout}
    if args.state != "head":
        obs["skipped"] = "the variant sweep runs once, at head"
        obs["_skipped"] = ["variant sweep"]
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0
    art = args.out.parent / f"{args.state}_artifacts"
    art.mkdir(parents = True, exist_ok = True)
    summ = art / "is3_summary.json"
    cmd = [args.python, "-u", str(HERE / "is3_variants.py"), "--out", str(summ), "--python", args.python,
           "--steps", args.steps, "--extra-env", args.extra_env]
    if args.variants:
        cmd += ["--variants", args.variants]
    env = dict(os.environ)
    env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    with open(art / "is3_variants.log", "w") as f:
        rc = subprocess.run(cmd, env = env, stdout = f, stderr = subprocess.STDOUT, cwd = str(art)).returncode
    obs["rc"] = rc
    try:
        obs["summary"] = json.loads(summ.read_text())
    except Exception as e:  # noqa: BLE001
        obs["summary_error"] = repr(e)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
