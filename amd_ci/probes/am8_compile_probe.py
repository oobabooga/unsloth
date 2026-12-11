#!/usr/bin/env python3
"""Probe: compiled (Dynamo on) vs eager (TORCHDYNAMO_DISABLE=1) Unsloth LoRA SFT on Windows ROCm gfx1151.
Base and head are code-identical (a no-op patch), so each mode runs once per state: base off/on, head on/off (ABBA),
and the two states are the A/A pair. Each arm is a fresh process. Observes only; writes JSON to --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 2400)
ap.add_argument("--steps", type = int, default = 40)
ap.add_argument("--model", default = "unsloth/gemma-3-270m-it")
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
env = dict(os.environ, PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
           UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1",
           HF_HUB_DISABLE_TELEMETRY = "1")
for k in ("UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "UNSLOTH_BLOCK_COMPILE", "PYTEST_ADDOPTS"):
    env.pop(k, None)
env["HF_HOME"] = str(Path(tempfile.gettempdir()) / "am8_hf")
obs = {"state": a.state, "checkout": ck, "cells": {}}
order = ["off", "on"] if a.state == "base" else ["on", "off"]
if a.state not in ("base", "head"):
    obs["_skipped"] = True
    order = []
for mode in order:
    work = Path(tempfile.mkdtemp(prefix = f"am8c_{a.state}_{mode}_"))
    out = work / "cell.json"
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"), TORCHINDUCTOR_CACHE_DIR = str(work / "inductor"),
                TRITON_CACHE_DIR = str(work / "triton"))
    if mode == "off":
        cenv["TORCHDYNAMO_DISABLE"] = "1"
    try:
        p = subprocess.run([a.python, "-u", str(HERE / "am8_compile_cell.py"), "--out", str(out), "--steps", str(a.steps), "--model", a.model, "--fast-model"],
                           env = cenv, cwd = work, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = a.timeout)
        cell = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"stage": "no_output"}
        cell["rc"] = p.returncode
        cell["stdout_tail"] = (p.stdout or "")[-3000:]
        cell["stderr_tail"] = (p.stderr or "")[-3000:]
    except subprocess.TimeoutExpired:
        cell = {"stage": "timeout"}
    obs["cells"][mode] = cell
a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
