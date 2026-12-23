#!/usr/bin/env python3
"""Packed-row self-check on real models, per checkout: the trainer's verdict, a few training steps, and (head) every
compiled block against its uncompiled forward plus a compiled attention broken on purpose. Observes only."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state"); ap.add_argument("--checkout"); ap.add_argument("--out")
ap.add_argument("--models", default = "unsloth/gemma-3-1b-it,unsloth/Qwen3.5-0.8B,unsloth/LFM2.5-1.2B-Instruct")
a, _ = ap.parse_known_args()
tree = str(Path(a.checkout).resolve())
sys.path.insert(0, tree)
obs = {"state": a.state, "checkout": tree, "cells": {}}
import torch
obs.update(torch = torch.__version__, hip = torch.version.hip, gpu_available = torch.cuda.is_available())
if obs["gpu_available"]:
    obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
cell = str(Path(__file__).with_name("packed_cell.py"))
for model in a.models.split(","):
    for mode in ("run", "diag"):
        scratch = tempfile.mkdtemp(dir = os.environ.get("RUNNER_TEMP"))
        env = {**os.environ, "PYTHONPATH": tree + os.pathsep + os.environ.get("PYTHONPATH", ""), "LOAD4": "0", "OPTIM": "adamw_torch",
               "STEPS": "3", "TORCHINDUCTOR_CACHE_DIR": scratch + "/ind", "TRITON_CACHE_DIR": scratch + "/tri",
               "UNSLOTH_COMPILE_LOCATION": scratch + "/ucc", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
        try:
            p = subprocess.run([sys.executable, cell, tree, model, mode], env = env, cwd = scratch, text = True,
                               stdout = subprocess.PIPE, stderr = subprocess.STDOUT, timeout = 1500)
            hit = [l for l in p.stdout.splitlines() if l.startswith("CELL ")]
            r = json.loads(hit[-1][5:]) if hit else {"error": "\n".join(p.stdout.splitlines()[-25:])[-3500:]}
            r["rc"] = p.returncode
            r["notes"] = [l[:220] for l in p.stdout.splitlines() if "Unsloth:" in l][:20]
        except subprocess.TimeoutExpired:
            r = {"error": "timeout"}
        obs["cells"][f"{model}|{mode}"] = r
        print(a.state, model, mode, json.dumps(r)[:1500], flush = True)
        Path(a.out).write_text(json.dumps(obs, indent = 1))
