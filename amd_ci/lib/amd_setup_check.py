#!/usr/bin/env python3
"""AMD setup check: the job's interpreter has ROCm torch, sees the gfx1151, computes in bf16, and
unsloth agrees. Exit 1 on any miss, so a broken setup fails the job before a differential reads it.

Runs probes/bf16_probe.py once (on the BASE checkout by default: a head that breaks unsloth is the
differential's finding, not a setup failure) and judges it with criteria/bf16_no_regression.py.

  python amd_ci/lib/amd_setup_check.py --python "$AMD_CI_PY" --checkout "$AMD_CI_WORK/states/base" \\
      --out "$AMD_CI_WORK/out/setup_check.json" [--unsloth required|optional|skip]

`--unsloth optional` (the Windows venv, which carries ROCm torch but no unsloth) records the import
result without failing on it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLKIT = HERE.parent


def _load_criteria():
    spec = importlib.util.spec_from_file_location("bf16_crit", TOOLKIT / "criteria" / "bf16_no_regression.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod



# Runtime errors a fresh process clears (seen on the Windows gfx1151 boxes), as opposed to a missing / CPU torch.
TRANSIENT = re.compile(r"HIPBLAS_STATUS_(?:INVALID_VALUE|INTERNAL_ERROR|EXECUTION_FAILED|NOT_INITIALIZED)"
                       r"|hipErrorLaunchFailure|hipErrorNotReady")


def _run_probe(cmd: list, env: dict, obs_path: Path) -> tuple[dict, int]:
    obs_path.unlink(missing_ok = True)   # never judge a stale observation from an earlier run
    rc = subprocess.run(cmd, env = env).returncode
    try:
        obs = json.loads(obs_path.read_text(encoding = "utf-8"))
        if not isinstance(obs, dict):
            raise ValueError("observation is not a JSON object")
    except (OSError, ValueError) as e:
        obs = {"_missing_output": True, "_parse_error": str(e)}
    obs["_probe_rc"] = rc
    return obs, rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--unsloth", choices = ("required", "optional", "skip"), default = "required")
    args = ap.parse_args()

    args.out.parent.mkdir(parents = True, exist_ok = True)
    obs_path = args.out.with_name(args.out.stem + "_obs.json")
    cmd = [args.python, str(TOOLKIT / "probes" / "bf16_probe.py"), "--state", "setup",
           "--checkout", args.checkout, "--out", str(obs_path)]
    cmd += ["--unsloth", {"required": "required", "optional": "auto", "skip": "skip"}[args.unsloth]]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([args.checkout] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    crit = _load_criteria()
    for attempt in (1, 2):
        obs, rc = _run_probe(cmd, env, obs_path)
        problems = ([f"bf16 probe exited {rc}"] if rc else []) + (crit.environment_problems(obs) or crit.bf16_problems(obs))
        if not problems or attempt == 2 or not TRANSIENT.search(json.dumps(obs, default = str)):
            break
        # 12-13 am24-zoo3681-win: hipBLASLt answered HIPBLAS_STATUS_INVALID_VALUE on the bf16 matmul, and the
        # same check passed on a rerun 6 min later. One retry in a fresh process before failing the job.
        print("setup check: transient HIP/hipBLAS error, retrying once in a fresh process: " + "; ".join(problems))
    obs["_attempts"] = attempt
    unsloth = [] if crit.environment_problems(obs) else crit.unsloth_problems(obs)
    if args.unsloth == "required":
        problems += unsloth
    report = {"ok": not problems, "problems": problems, "unsloth_mode": args.unsloth,
              "unsloth_problems": unsloth,
              "observation": obs}
    args.out.write_text(json.dumps(report, indent = 2, default = str), encoding = "utf-8")
    print(f"python {obs.get('python')}  torch {obs.get('torch')}  hip {obs.get('hip')}  "
          f"device {obs.get('device_name')} {obs.get('arch')}")
    m = obs.get("matmul") or {}
    print(f"bf16 matmul: {m.get('dtype')} on {m.get('device')}, rel err vs fp32 {m.get('rel_err_vs_fp32')}")
    print(f"LoRA step bf16: {obs.get('lora_bf16')}  loss gap {obs.get('lora_loss_rel_gap')}  "
          f"grad gap {obs.get('lora_grad_rel_gap')}")
    print(f"unsloth: {obs.get('unsloth_file') or obs.get('unsloth_error') or 'not imported'}  "
          f"is_bfloat16_supported={obs.get('unsloth_bf16_supported')}")
    if unsloth and args.unsloth == "optional":
        print("note (unsloth optional here): " + "; ".join(unsloth))
    if problems:
        print("\nSETUP CHECK FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nsetup check ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
