#!/usr/bin/env python3
"""Probe (AM16 end to end): the Studio training spawn's BLAS env decision on Windows gfx1151.
Per arm, a parent process does what the Studio backend does before it spawns a training worker: imports torch
(hardware detection), asks core.training.rocm_blas_env.worker_blas_env(config) for the worker env (absent at the
base = {}), applies it with utils.hf_cache_settings.child_environment_for_spawn and starts a spawn-context child.
The child (fresh interpreter, env inherited exactly as Studio's worker) runs a short Unsloth SFT and reports
torch.backends.cuda.preferred_blas_library() and step times. Observes only; writes JSON to --out."""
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
ap.add_argument("--arms", default = "q17_lora_a,q06_lora,q17_ff,q17_lora_b")
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
ARMS = {
    "q17_lora_a": ("unsloth/Qwen3-1.7B", "LoRA/QLoRA", False),
    "q17_lora_b": ("unsloth/Qwen3-1.7B", "LoRA/QLoRA", False),
    "q17_qlora": ("unsloth/Qwen3-1.7B-bnb-4bit", "LoRA/QLoRA", True),
    "q06_lora": ("unsloth/Qwen3-0.6B", "LoRA/QLoRA", False),
    "q17_ff": ("unsloth/Qwen3-1.7B", "Full Finetuning", False),
    # Same cell without the torch-holding parent and spawn: rocBLAS, to compare the Studio-shaped launch with a plain one.
    "q17_direct_a": ("unsloth/Qwen3-1.7B", "LoRA/QLoRA", False),
    "q17_direct_b": ("unsloth/Qwen3-1.7B", "LoRA/QLoRA", False),
}
PARENT = r'''
import json, multiprocessing as mp, os, runpy, sys


def child(cell_argv):
    sys.argv = cell_argv
    runpy.run_path(cell_argv[0], run_name = "__main__")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(sys.argv[1], "studio", "backend"))
    import torch  # the Studio parent has torch loaded (hardware detection) before any spawn
    torch.cuda.is_available()
    spec = json.loads(sys.argv[2])
    res = {"parent_torch": torch.__version__, "parent_hip": torch.version.hip}
    try:
        from core.training.rocm_blas_env import worker_blas_env
        import core.training.rocm_blas_env as m
        res["module_file"] = m.__file__
        res["params"] = m._model_params(spec["config"], None)
        env = worker_blas_env(spec["config"], None)
    except ImportError as e:
        res["module_file"] = None; res["import_error"] = repr(e)[:200]
        env = {}
    res["worker_env"] = env
    from utils.hf_cache_settings import child_environment_for_spawn
    ctx = mp.get_context("spawn")
    with child_environment_for_spawn(env):
        p = ctx.Process(target = child, args = (spec["cell_argv"],))
        p.start()
    p.join()
    res["child_exitcode"] = p.exitcode
    res["parent_env_after"] = os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT")
    open(spec["parent_out"], "w", encoding = "utf-8").write(json.dumps(res))
'''
env = dict(os.environ, UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8",
           PYTHONUTF8 = "1", HF_HUB_DISABLE_TELEMETRY = "1",
           PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "UNSLOTH_ROCM_PREFER_ROCBLAS", "PYTEST_ADDOPTS"):
    env.pop(k, None)
env["HF_HOME"] = str(Path(tempfile.gettempdir()) / "am16_hf")
obs = {"state": a.state, "checkout": ck, "cells": {}}
a.out.parent.mkdir(parents = True, exist_ok = True)
for name in [x for x in a.arms.split(",") if x]:
    model, ttype, q4 = ARMS[name]
    work = Path(tempfile.mkdtemp(prefix = f"am16e_{a.state}_{name}_"))
    cell_out, parent_out, script = work / "cell.json", work / "parent.json", work / "parent.py"
    script.write_text(PARENT, encoding = "utf-8")
    cell_argv = [str(HERE / "am16_cell.py"), "--out", str(cell_out), "--steps", str(a.steps), "--prof-steps", "0",
                 "--model", model, "--seq", "1024", "--bs", "2"] + (["--load-4bit"] if q4 else []) + (["--full-ft"] if ttype == "Full Finetuning" else [])
    spec = {"config": {"model_name": model, "training_type": ttype, "load_in_4bit": q4, "max_seq_length": 1024},
            "cell_argv": cell_argv, "parent_out": str(parent_out)}
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"), TORCHINDUCTOR_CACHE_DIR = str(work / "inductor"),
                TRITON_CACHE_DIR = str(work / "triton"))
    try:
        argv = [a.python, "-u"] + (cell_argv if "direct" in name else [str(script), ck, json.dumps(spec)])
        p = subprocess.run(argv, env = cenv, cwd = work,
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = a.timeout)
        so, se, rc = p.stdout or "", p.stderr or "", p.returncode
    except subprocess.TimeoutExpired:
        so, se, rc = "", "", "timeout"
    cell = json.loads(cell_out.read_text(encoding = "utf-8")) if cell_out.exists() else {"stage": "no_output"}
    cell["parent"] = json.loads(parent_out.read_text(encoding = "utf-8")) if parent_out.exists() else None
    cell["rc"] = rc
    cell.pop("gc_diag", None); cell.pop("alloc_stats", None)
    cell["stderr_tail"] = se[-3000:]
    (a.out.parent / f"{a.out.stem}_{name}_log.txt").write_text((so + "\n" + se)[-1_000_000:], encoding = "utf-8")
    obs["cells"][name] = cell
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
