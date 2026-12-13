#!/usr/bin/env python3
"""Probe (unsloth #23102 follow up): HIP per-weight AdamW launcher cache with a 2 GiB+ tensor after a small one.
Observes only; JSON to --out. One subprocess per cell."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
CELLS = {"adamw32_env": {"UNSLOTH_BNB_SHIM_MULTI_TENSOR": "0"}, "adamw8_env": {"UNSLOTH_BNB_SHIM_MULTI_TENSOR": "0"},
         "adamw32_groups": {}}
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True)
ap.add_argument("--out", required=True, type=Path); ap.add_argument("--python", default=sys.executable)
ap.add_argument("--timeout", type=int, default=1200)
a = ap.parse_args()
ck = Path(a.checkout).resolve()
obs = {"state": a.state, "checkout": str(ck), "cells": {}}
try:
    obs["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ck, capture_output=True, text=True).stdout.strip()
except Exception as e:
    obs["commit"] = f"ERR {e}"
work = Path(tempfile.mkdtemp(prefix=f"kt2_{a.state}_"))
for cell, extra in CELLS.items():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ck)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
               UNSLOTH_DISABLE_AUTO_UPDATES="1", PYTHONUNBUFFERED="1", **extra)
    env.pop("UNSLOTH_BNB_SHIM_MULTI_TENSOR", None) if not extra else None
    outp = work / f"{cell}.json"
    try:
        p = subprocess.run([a.python, str(HERE / "kt2_hip2gb_cell.py"), str(outp), cell], cwd=work, env=env,
                           capture_output=True, text=True, timeout=a.timeout)
        c = json.loads(outp.read_text()) if outp.exists() else {"error": "no output"}
        c["rc"] = p.returncode; c["stderr_tail"] = p.stderr[-1500:]
    except Exception as e:
        c = {"error": f"{type(e).__name__}: {e}"}
    obs["cells"][cell] = c
    a.out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
a.out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
