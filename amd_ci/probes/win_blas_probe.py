#!/usr/bin/env python3
"""Probe: which BLAS backend does a Studio training worker get on this host, per state?

For each config the parent (torch imported, like the Studio backend) computes the env its spawn site
would add (the state's core/training/rocm_blas_env.py when it exists, else nothing), then a fresh
spawn-context child with that env imports torch and reports preferred_blas_library() and runs a bf16
GEMM. Model size is passed in (no network); everything else is the state's real code on real torch.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

CONFIGS = {
    "lora_1_7b": ({"model_name": "unsloth/Qwen3-1.7B", "training_type": "LoRA/QLoRA"}, 1_720_574_976),
    "qlora_4b": ({"model_name": "unsloth/Qwen3-4B", "training_type": "LoRA/QLoRA", "load_in_4bit": True}, 4_022_468_096),
    "lora_0_6b": ({"model_name": "unsloth/Qwen3-0.6B", "training_type": "LoRA/QLoRA"}, 596_041_728),
    "full_1_7b": ({"model_name": "unsloth/Qwen3-1.7B", "training_type": "Full Finetuning"}, 1_720_574_976),
}


def _child(q):
    try:
        import torch

        out = {"preferred": str(torch.backends.cuda.preferred_blas_library())}
        a = torch.randn(512, 512, device = "cuda", dtype = torch.bfloat16)
        b = torch.randn(512, 512, device = "cuda", dtype = torch.bfloat16)
        c = (a @ b).float()
        ref = a.float() @ b.float()
        out["gemm_rel_err"] = float((c - ref).abs().max() / ref.abs().max())
        out["env"] = os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT")
        q.put(out)
    except Exception:
        q.put({"error": traceback.format_exc()[-800:]})


def _props_arch(props):
    for attr in ("gcnArchName", "gcn_arch_name", "arch_name", "gfx_arch_name"):
        v = (getattr(props, attr, "") or "").split(":")[0].strip().lower()
        if v:
            return v
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    args = ap.parse_args()
    backend = (args.checkout / args.subdir).resolve()
    obs = {"state": args.state, "platform": sys.platform, "python": sys.executable, "configs": {}}
    for k in ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "UNSLOTH_ROCM_PREFER_ROCBLAS"):
        os.environ.pop(k, None)
    try:
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu_available"] = bool(torch.cuda.is_available())
        obs["arch"] = _props_arch(torch.cuda.get_device_properties(0)) if obs["gpu_available"] else ""
    except Exception:
        obs["torch_error"] = traceback.format_exc()[-800:]
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    module = backend / "core" / "training" / "rocm_blas_env.py"
    obs["has_rule_module"] = module.is_file()
    worker_blas_env = None
    if module.is_file():
        try:
            from core.training.rocm_blas_env import worker_blas_env

            import core.training.rocm_blas_env as m

            obs["rule_module_file"] = str(Path(m.__file__).resolve())
        except Exception:
            obs["import_error"] = traceback.format_exc()[-800:]
    ctx = mp.get_context("spawn")
    for name, (config, params) in CONFIGS.items():
        rec = {}
        try:
            env = worker_blas_env(config, params_fn = lambda c, t, p = params: p) if worker_blas_env else {}
            rec["added_env"] = env
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                q = ctx.Queue()
                p = ctx.Process(target = _child, args = (q,))
                p.start()
                rec["child"] = q.get(timeout = 300)
                p.join(60)
                rec["child_rc"] = p.exitcode
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        except Exception:
            rec["error"] = traceback.format_exc()[-800:]
        obs["configs"][name] = rec
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
