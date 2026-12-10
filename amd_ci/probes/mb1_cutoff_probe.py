#!/usr/bin/env python3
"""Probe, one state: mb1_cutoff_cell.py in three fresh processes.
  cache_off    TORCHINDUCTOR_FX_GRAPH_CACHE=0 (and the AOT autograd cache off)
  cache_fresh  FX graph cache ON, TORCHINDUCTOR_CACHE_DIR = a new, empty directory of this state
  cache_shared FX graph cache ON, one directory shared by every state of this job (reported, not judged: it depends
               on which state ran first)
Observes only; JSON via --out."""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
args = ap.parse_args()
out = args.out.resolve()
work = out.parent / f"{args.state}_cutoff"
work.mkdir(parents = True, exist_ok = True)
shared = out.parent.parent / "mb1_shared_inductor_cache"
shared.mkdir(parents = True, exist_ok = True)
obs = {"state": args.state, "checkout": args.checkout, "cells": {}, "shared_dir": str(shared),
       "shared_dir_entries_before": sum(1 for _ in shared.rglob("*"))}
obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True, text = True).stdout.strip()
configs = {
    "cache_off": {"TORCHINDUCTOR_FX_GRAPH_CACHE": "0", "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
                  "TORCHINDUCTOR_CACHE_DIR": str(work / "cache_off_dir")},
    "cache_fresh": {"TORCHINDUCTOR_FX_GRAPH_CACHE": "1", "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
                    "TORCHINDUCTOR_CACHE_DIR": str(work / "cache_fresh_dir")},
    "cache_shared": {"TORCHINDUCTOR_FX_GRAPH_CACHE": "1", "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
                     "TORCHINDUCTOR_CACHE_DIR": str(shared)},
}
for name, extra in configs.items():
    d = Path(extra["TORCHINDUCTOR_CACHE_DIR"])
    d.mkdir(parents = True, exist_ok = True)
    env = dict(os.environ)
    env.update(extra)
    env.update(UNSLOTH_IS_PRESENT = "1", UNSLOTH_MOE_GROUPED_TRITON = "1", UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS = "16")
    cell_out = work / f"{name}.json"
    log = work / f"{name}.log"
    entries_before = sum(1 for _ in d.rglob("*"))
    with open(log, "w") as fh:
        try:
            rc = subprocess.run([sys.executable, "-u", str(HERE / "mb1_cutoff_cell.py"), "--out", str(cell_out)],
                                cwd = args.checkout, env = env, stdout = fh, stderr = subprocess.STDOUT, timeout = 1500).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec = json.loads(cell_out.read_text()) if cell_out.is_file() else {"missing_output": True}
    rec.update(rc = rc, cache_entries_before = entries_before, log_tail = log.read_text(errors = "replace")[-2000:])
    obs["cells"][name] = rec
    out.write_text(json.dumps(obs, indent = 1, default = str))
out.write_text(json.dumps(obs, indent = 1, default = str))
