#!/usr/bin/env python3
"""ag5 probe: Unsloth narrow-row RMSNorm (Qwen3 q_norm / k_norm, head_dim 128) NaN on RDNA 3.5 APUs, at one state.

Cells (separate processes, the state's checkout first on PYTHONPATH):
  stress           fast_rms_layernorm vs fp32 reference, 5 shapes x --iters calls
  sft_pf_1..3      packed (padding-free auto) Qwen3-0.6B LoRA SFT, 8 steps each
  sft_pf0          padding_free=False control, 8 steps
Observes only; JSON via --out. The merge state is recorded and skipped.
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = {"stress": ["--mode", "stress"], "sft_pf_1": ["--mode", "sft"], "sft_pf_2": ["--mode", "sft"],
         "sft_pf_3": ["--mode", "sft"], "sft_pf0": ["--mode", "sft", "--pf", "false"]}
CLEARED = ("UNSLOTH_RMSNORM_MULTIROW", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FUSED_QKNORM_ROPE")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--iters", type = int, default = 400)
    args, _ = ap.parse_known_args()
    out = args.out.resolve()
    d = out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "cells": {}}
    if args.state == "merge":
        obs["_skipped"] = ["all cells: base vs head is the comparison"]
        out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([args.checkout] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    for k in CLEARED:
        env.pop(k, None)
    for name, extra in CELLS.items():
        j, log = d / f"cell_{args.state}_{name}.json", d / f"cell_{args.state}_{name}.log"
        cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(d / f"ucc_{args.state}_{name}"))
        cmd = [args.python, str(HERE / "ag5_rmsnan_cell.py"), "--out", str(j), "--iters", str(args.iters), *extra]
        with open(log, "wb") as fh:
            try:
                rc = subprocess.run(cmd, cwd = str(d), env = cenv, stdout = fh, stderr = subprocess.STDOUT, timeout = 1800).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"rc": rc}
        try:
            rec.update(json.loads(j.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["missing_output"] = repr(e)
        rec["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-2500:]
        obs["cells"][name] = rec
        out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
