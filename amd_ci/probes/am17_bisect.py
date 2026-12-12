#!/usr/bin/env python3
"""Probe (AM17): why a Qwen3-1.7B LoRA cell trains slower when a Studio-style parent spawns it.
Each arm launches the same cell (am17_cell.py via am17_child.py) with one launch factor changed:
direct (probe -> python cell), or probe -> am17_parent.py (parent state x launch method x env).
Records per-step times, a 3-step profiler window (GPU busy vs wall), and the child's launch facts
(env, priority, affinity, job object, power throttling, torch threads). Observes only; JSON to --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 1500)
ap.add_argument("--steps", type = int, default = 23)
ap.add_argument("--prof-steps", type = int, default = 3)
ap.add_argument("--model", default = "unsloth/Qwen3-1.7B")
ap.add_argument("--ship", nargs = "*", default = [], help = "sibling files (lets remote packers ship them)")
ap.add_argument("--arms", default = "direct,mp:init,mp:none,mp:import,popen:init,popen:none,mp:init:pre_torch,mp:alloc,mp_studio:studio_main,direct")
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
env = dict(os.environ, UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8",
           PYTHONUTF8 = "1", HF_HUB_DISABLE_TELEMETRY = "1",
           PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "UNSLOTH_ROCM_PREFER_ROCBLAS", "PYTEST_ADDOPTS"):
    env.pop(k, None)
hf = Path(tempfile.gettempdir()) / "am17_hf"
env["HF_HOME"] = str(hf)
env["HF_HUB_CACHE"] = str(hf / "hub")
obs = {"state": a.state, "checkout": ck, "python": a.python, "cells": {}}
a.out.parent.mkdir(parents = True, exist_ok = True)
seen = {}
for arm in [x for x in a.arms.split(",") if x]:
    seen[arm] = seen.get(arm, 0) + 1
    name = arm if seen[arm] == 1 else f"{arm}#{seen[arm]}"
    work = Path(tempfile.mkdtemp(prefix = f"am17_{a.state}_"))
    cell_out, diag, parent_out = work / "cell.json", work / "diag.json", work / "parent.json"
    child_argv = None
    arm_env = {}
    if "@" in arm:
        arm, extra = arm.split("@", 1)
        arm_env = dict(kv.split("=", 1) for kv in extra.split("+") if kv)
    flags = []
    if "!" in arm:
        arm, fl = arm.split("!", 1)
        flags = {"q4": ["--load-4bit", "--model", "unsloth/Qwen3-1.7B-bnb-4bit"], "ff": ["--full-ft"]}[fl]
    child_argv = [str(diag), str(HERE / "am17_cell.py"), "--out", str(cell_out), "--steps", str(a.steps),
                  "--prof-steps", str(a.prof_steps), "--model", a.model, "--seq", "1024", "--bs", "2"] + flags
    parts = arm.split(":")
    if parts[0] == "direct":
        argv = [a.python, "-u", str(HERE / "am17_child.py")] + child_argv
    else:
        spec = {"launch": parts[0], "torch": parts[1], "env": parts[2] if len(parts) > 2 else "inherit",
                "child_argv": child_argv, "parent_out": str(parent_out)}
        argv = [a.python, "-u", str(HERE / "am17_parent.py"), ck, json.dumps(spec)]
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"), TORCHINDUCTOR_CACHE_DIR = str(work / "inductor"),
                TRITON_CACHE_DIR = str(work / "triton"), **arm_env)
    try:
        p = subprocess.run(argv, env = cenv, cwd = work, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = a.timeout)
        so, se, rc = p.stdout or "", p.stderr or "", p.returncode
    except subprocess.TimeoutExpired as e:
        so, se, rc = str(e.stdout or ""), str(e.stderr or ""), "timeout"
    cell = json.loads(cell_out.read_text(encoding = "utf-8")) if cell_out.exists() else {"stage": "no_output"}
    cell["diag"] = json.loads(diag.read_text(encoding = "utf-8")) if diag.exists() else None
    cell["parent"] = json.loads(parent_out.read_text(encoding = "utf-8")) if parent_out.exists() else None
    cell["rc"] = rc
    cell.pop("gc_diag", None); cell.pop("alloc_stats", None)
    cell["stderr_tail"] = se[-3000:]
    (a.out.parent / f"{a.out.stem}_{name.replace(':', '-').replace('#', '_')}_log.txt").write_text((so + "\n" + se)[-500_000:], encoding = "utf-8")
    obs["cells"][name] = cell
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
