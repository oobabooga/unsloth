#!/usr/bin/env python3
"""Probe (AM16): Windows gfx1151 rocBLAS vs hipBLASLt per training config (model x LoRA/QLoRA/full x seq).
Each cell runs twice per state: TORCH_BLAS_PREFER_HIPBLASLT unset (rocBLAS, Windows default) and =1 (hipBLASLt),
order alternated per cell and per repeat. Base and head are code-identical (no-op patch), so base vs head of one
backend is the A/A pair. Each arm is a fresh process with its own caches. Observes only; writes JSON to --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 1800)
ap.add_argument("--steps", type = int, default = 20)
ap.add_argument("--bs", type = int, default = 2)
ap.add_argument("--cells", required = True, help = "model:mode:seq,... model q06|q17|q4, mode lora|q4b|ff")
ap.add_argument("--repeats", type = int, default = 1)
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
env = dict(os.environ, PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
           UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1",
           HF_HUB_DISABLE_TELEMETRY = "1")
for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_BLAS_PREFER_HIPBLASLT",
          "TORCH_BLAS_PREFER_CUBLASLT", "UNSLOTH_ROCM_PREFER_ROCBLAS", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "PYTEST_ADDOPTS"):
    env.pop(k, None)
env["HF_HOME"] = str(Path(tempfile.gettempdir()) / "am16_hf")
MODELS = {"q06": "unsloth/Qwen3-0.6B", "q17": "unsloth/Qwen3-1.7B", "q4": "unsloth/Qwen3-4B"}
obs = {"state": a.state, "checkout": ck, "cells": {}, "argv": sys.argv[1:]}
cells = [c.split(":") for c in a.cells.split(",") if c]
a.out.parent.mkdir(parents = True, exist_ok = True)
order = []
for r in range(a.repeats):
    for i, (m, mode, seq) in enumerate(cells):
        bes = ["rb", "lt"] if (i + r + (a.state == "head")) % 2 == 0 else ["lt", "rb"]
        order += [(m, mode, seq, be, r) for be in bes]
for m, mode, seq, be, r in order:
    name = f"{m}_{mode}_{seq}_{be}#{r}"
    work = Path(tempfile.mkdtemp(prefix = f"am16_{a.state}_{m}_{mode}_{seq}_{be}_"))
    out = work / "cell.json"
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"), TORCHINDUCTOR_CACHE_DIR = str(work / "inductor"),
                TRITON_CACHE_DIR = str(work / "triton"))
    if be == "lt":
        cenv["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    model = MODELS[m] + ("-bnb-4bit" if mode == "q4b" else "")
    cmd = [a.python, "-u", str(HERE / "am16_cell.py"), "--out", str(out), "--steps", str(a.steps), "--prof-steps", "0",
           "--model", model, "--seq", seq, "--bs", str(a.bs)]
    cmd += {"lora": [], "q4b": ["--load-4bit"], "ff": ["--full-ft"]}[mode]
    try:
        p = subprocess.run(cmd, env = cenv, cwd = work, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = a.timeout)
        so, se, rc = p.stdout or "", p.stderr or "", p.returncode
    except subprocess.TimeoutExpired as e:
        so = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = "timeout"
    cell = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"stage": "no_output"}
    cell["rc"] = rc
    cell.pop("gc_diag", None); cell.pop("alloc_stats", None)
    cell["stderr_tail"] = se[-2500:]
    cell["stdout_tail"] = so[-1500:]
    (a.out.parent / f"{a.out.stem}_{name.replace(chr(35), chr(95))}_log.txt").write_text((so + "\n" + se)[-1_000_000:], encoding = "utf-8")
    obs["cells"][name] = cell
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
