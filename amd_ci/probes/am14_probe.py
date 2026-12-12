#!/usr/bin/env python3
"""Probe (AM14, from AM12): Qwen3 bf16 LoRA step profile on ROCm. Earlier text: Unsloth block compile first-step cost on gfx1151 (Qwen3.5-0.8B hybrid, packed GGUF and bf16, LoRA,
offload_layers='auto'). Code-identical states (no-op patch): base runs g_on / g_off / h_on, head runs
g_on (A/A repeat) / g_noat (pointwise autotune off) / g_cap (max_memory cap so layers swap).
Each arm is a fresh process with its own Unsloth / Inductor / Triton caches and TORCH_LOGS=recompiles,graph_breaks.
Observes only; writes JSON to --out."""
from __future__ import annotations
import argparse, json, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 2700)
ap.add_argument("--steps", type = int, default = 5)
ap.add_argument("--arms-base", default = "g_on,g_off")
ap.add_argument("--arms-head", default = "g_on,g_off")
ap.add_argument("--repeats", type = int, default = 1)
ap.add_argument("--pip-extra", default = "")
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
env = dict(os.environ, PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
           UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1",
           HF_HUB_DISABLE_TELEMETRY = "1", TORCH_LOGS = "recompiles,graph_breaks")
for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "UNSLOTH_ROCM_PREFER_ROCBLAS", "UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "UNSLOTH_BLOCK_COMPILE", "PYTEST_ADDOPTS"):
    env.pop(k, None)
env.pop("UNSLOTH_FLA_AUTOTUNE", None)
env["HF_HOME"] = str(Path(tempfile.gettempdir()) / "am14_hf")
ARMS = {
    "micro": (["@micro"], {}),
    "micro_lt": (["@micro"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "micro_rb": (["@micro"], {"TORCH_BLAS_PREFER_HIPBLASLT": "0"}),
    "q17": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0"], {}),
    "q17_lt": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "q17_rb": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0"], {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}),
    "q17_prof": (["--model", "unsloth/Qwen3-1.7B"], {}),
    "q17_mk": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0", "--markers", "4"], {}),
    "q17_lt_mk": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0", "--markers", "4"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "q17_nc_mk": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0", "--markers", "4"], {"UNSLOTH_COMPILE_DISABLE": "1"}),
    "q06_ff": (["--model", "unsloth/Qwen3-0.6B", "--prof-steps", "0", "--full-ft"], {}),
    "q06_ff_lt": (["--model", "unsloth/Qwen3-0.6B", "--prof-steps", "0", "--full-ft"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "q17_4b": (["--model", "unsloth/Qwen3-1.7B-bnb-4bit", "--prof-steps", "0", "--load-4bit"], {}),
    "q17_4b_lt": (["--model", "unsloth/Qwen3-1.7B-bnb-4bit", "--prof-steps", "0", "--load-4bit"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "q06_512": (["--model", "unsloth/Qwen3-0.6B", "--prof-steps", "0", "--seq", "512"], {}),
    "q06_512_lt": (["--model", "unsloth/Qwen3-0.6B", "--prof-steps", "0", "--seq", "512"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "q06_1k": (["--model", "unsloth/Qwen3-0.6B", "--prof-steps", "0"], {}),
    "q06_1k_lt": (["--model", "unsloth/Qwen3-0.6B", "--prof-steps", "0"], {"TORCH_BLAS_PREFER_HIPBLASLT": "1"}),
    "q17_late": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0", "--steps", "3"], {"AM14_LATE_ENV": "torch"}),
    "micro_bias": (["@micro"], {"DISABLE_ADDMM_CUDA_LT": "0"}),
    "q17_rp_mk": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0", "--markers", "4"], {"PYTORCH_ALLOC_CONF": "roundup_power2_divisions:[32:256,64:128,256:64,>:32]"}),
    "micro_late": (["@micro"], {"AM14_LATE_ENV": "cuda"}),
    "q17_rb_mk": (["--model", "unsloth/Qwen3-1.7B", "--prof-steps", "0", "--markers", "4"], {"UNSLOTH_ROCM_PREFER_ROCBLAS": "1"}),
}
_arms = {"base": a.arms_base, "head": a.arms_head}.get(a.state, "")
# Interleaved repeats (on, off, on, off, ...) so drift on the host hits every arm alike.
order = [f"{n}#{r}" for r in range(a.repeats) for n in _arms.split(",") if n] if _arms else []
obs = {"state": a.state, "checkout": ck, "cells": {}}
if not order:
    obs["_skipped"] = True
a.out.parent.mkdir(parents = True, exist_ok = True)
# gguf_packed needs transformers >= 5.18 and the gguf package; the Studio venv pins older. Same venv for both
# states (runner-temp, wiped per job), so the upgrade is identical across them.
if order and a.pip_extra:
    pi = subprocess.run([a.python, "-m", "pip", "install", "-q", "-U", ] + a.pip_extra.split(),
                        capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    obs["pip_rc"] = pi.returncode
    obs["pip_tail"] = (pi.stdout + pi.stderr)[-2000:]
    v = subprocess.run([a.python, "-c", "import transformers, gguf; print(transformers.__version__)\ntry:\n import fla; print('fla', fla.__version__)\nexcept Exception as e: print('no fla', e)"],
                       capture_output = True, text = True)
    obs["transformers"] = (v.stdout or v.stderr).strip()[-300:]
_REASON = re.compile(r"triggered by the following guard failure\(s\):\s*\n?\s*-?\s*(.*)")
for name in order:
    extra, xenv = ARMS[name.split("#")[0]]
    work = Path(tempfile.mkdtemp(prefix = f"am14_{a.state}_{name.replace(chr(35), chr(95))}_"))
    out = work / "cell.json"
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"), TORCHINDUCTOR_CACHE_DIR = str(work / "inductor"),
                TRITON_CACHE_DIR = str(work / "triton"), **xenv)
    try:
        cmd = ([a.python, "-u", str(HERE / "am14_micro.py"), "--out", str(out)] if extra == ["@micro"] else
               [a.python, "-u", str(HERE / "am14_cell.py"), "--out", str(out), "--steps", str(a.steps)] + extra)
        if xenv.get("AM14_LATE_ENV") == "cuda":
            cmd = [a.python, "-u", "-c", "import os, sys, runpy, torch; torch.cuda.init(); torch.cuda.get_device_properties(0); torch.ones(1, device='cuda'); "
                   "os.environ['TORCH_BLAS_PREFER_HIPBLASLT'] = '1'; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
                   str(HERE / "am14_micro.py"), "--out", str(out), "--iters", "5"]
        p = subprocess.run(cmd,
                           env = cenv, cwd = work, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = a.timeout)
        so, se, rc = p.stdout or "", p.stderr or "", p.returncode
    except subprocess.TimeoutExpired as e:
        so = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = "timeout"
    cell = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"stage": "no_output"}
    cell["rc"] = rc
    both = so + "\n" + se
    cell["n_recompile_lines"] = len(re.findall(r"Recompiling function", both))
    cell["n_graph_break_lines"] = len(re.findall(r"Graph break", both))
    reasons = {}
    for m in _REASON.finditer(both):
        r = m.group(1).strip()[:200]
        reasons[r] = reasons.get(r, 0) + 1
    cell["recompile_reasons"] = dict(sorted(reasons.items(), key = lambda kv: -kv[1])[:40])
    cell["unsloth_lines"] = [l[:300] for l in both.splitlines() if l.startswith("Unsloth") and "Standardiz" not in l and "Tokeniz" not in l][:40]
    cell["stdout_tail"] = so[-2500:]
    cell["stderr_tail"] = se[-2500:]
    (a.out.parent / f"{a.out.stem}_{name.replace(chr(35), chr(95))}_log.txt").write_text(both[-3_000_000:], encoding = "utf-8")
    obs["cells"][name] = cell
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
