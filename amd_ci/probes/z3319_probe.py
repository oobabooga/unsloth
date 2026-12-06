#!/usr/bin/env python3
"""Probe for the unsloth-zoo grouped MoE Triton follow-up to #3319 at one state (zoo checkout first on PYTHONPATH,
UNSLOTH_IS_PRESENT=1), Linux gfx1151. Observes only; JSON to --out.
  1. z3319_selfcheck_cell.py: this state's moe_grouped_fp16._self_check_generic and triton_grouped_available on the GPU
     (the head's check adds the folded LoRA forward / accumulate vs fp64).
  2. pytest tests/test_moe_grouped_triton_generic.py and tests/test_moe_lora_fold.py as the state ships them (the
     base skips every needs_kernel test on HIP; the head runs them).
One shared venv via zoo_venv.build_venv (--venv, --head-checkout)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zoo_venv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--venv", type = Path, required = True)
ap.add_argument("--head-checkout", required = True)
a = ap.parse_args()
a.out = a.out.resolve()
ck = str(Path(a.checkout).resolve())
out_dir = a.out.parent / f"{a.state}_artifacts"
out_dir.mkdir(parents = True, exist_ok = True)
obs: dict = {"state": a.state, "checkout": ck, "platform": sys.platform}
if a.state not in ("base", "head"):
    obs["_skipped"] = ["everything"]
    a.out.write_text(json.dumps(obs), encoding = "utf-8")
    sys.exit(0)
obs["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = ck, capture_output = True, text = True).stdout.strip()


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


obs["venv"] = zoo_venv.build_venv(a.venv.resolve(), a.head_checkout, "torch==2.11.0+rocm7.13.0", "amd", None, out_dir)
save()
if obs["venv"].get("error"):
    sys.exit(0)
python = obs["venv"]["python"]
obs["zoo_import"] = zoo_venv.zoo_import(python, ck)
obs["selfcheck"] = zoo_venv.run_cell(python, HERE / "z3319_selfcheck_cell.py", [], ck, out_dir, f"{a.state}_selfcheck",
                                     timeout = 1200)
save()
obs["pytest"] = zoo_venv.run_pytest_per_file(python, ck, ["tests/test_moe_grouped_triton_generic.py", "tests/test_moe_grouped_triton_rocm_layout.py",
                                                          "tests/test_moe_lora_fold.py"], out_dir, a.state, 3000)
save()
