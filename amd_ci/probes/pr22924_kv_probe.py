#!/usr/bin/env python3
"""Probe: Qwen4 Auto KV pick on this real ROCm host, base vs head (PR 22924).

Observes only. Runs the checkout's planner through its own test harness with the
host's REAL probes (ROCm torch classification, APU ids, GPU vendors, torch flavour);
only the memory table, model metadata and the llama.cpp backend set are faked.
Two plans: 'real' (the real APU set) and 'discrete' (APU set emptied, as a
discrete card would read). Writes JSON to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path


def _kv(cmd):
    def flag(name):
        return cmd[len(cmd) - 1 - cmd[::-1].index(name) + 1] if name in cmd else None

    return flag("--cache-type-k"), flag("--cache-type-v"), int(flag("-c") or 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform}
    backend_dir = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend_dir))
    sys.path.insert(0, str(backend_dir / "tests"))
    os.environ.pop("UNSLOTH_QWEN4_KV_ROCM_F16", None)
    try:
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            obs["arch"] = getattr(p, "gcnArchName", None)
            obs["device_count"] = torch.cuda.device_count()
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    try:
        import core.inference.llama_cpp as lc
        from core.inference.llama_cpp import LlamaCppBackend
        from utils.llama_cpp_path_settings import host_gpu_vendors

        obs["llama_cpp_file"] = lc.__file__
        obs["has_gate"] = hasattr(LlamaCppBackend, "_qwen4_kv_rocm_f16_applies")
        obs["real"] = {
            "host_torch_is_rocm": LlamaCppBackend._host_torch_is_rocm(),
            "classification_answered": LlamaCppBackend._rocm_classification_answered(),
            "apu_ids": sorted(LlamaCppBackend._rocm_unified_memory_gpu_ids()),
            "vendors": sorted(host_gpu_vendors() or []) if host_gpu_vendors() is not None else None,
        }
    except Exception:  # noqa: BLE001
        obs["import_error"] = traceback.format_exc()[-2000:]
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0

    from _pytest.monkeypatch import MonkeyPatch

    def plan(kind: str):
        import test_kv_step_auto_planner as t

        mp = MonkeyPatch()
        calls = []
        try:
            t._gate(mp, {**t._NEW_CUDA, "backend": "rocm"})
            mp.setattr(
                LlamaCppBackend,
                "_installed_ggml_backends",
                staticmethod(lambda _binary = None: frozenset({"hip"})),
            )
            if kind == "discrete":
                mp.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set()))
            if hasattr(LlamaCppBackend, "_qwen4_kv_rocm_f16_applies"):
                orig = LlamaCppBackend._qwen4_kv_rocm_f16_applies

                def spy(self, binary, gpu_indices):
                    r = orig(self, binary, gpu_indices)
                    calls.append({"gpu_indices": list(gpu_indices or []), "result": r})
                    return r

                mp.setattr(LlamaCppBackend, "_qwen4_kv_rocm_f16_applies", spy)
            mp.setattr(LlamaCppBackend, "_moe_cache_on_any_spill", lambda self, _path: True)
            d = Path(tempfile.mkdtemp(prefix = f"pr22924_{kind}_"))
            llama, gguf = t._dense_backend(
                d, weights_gib = 8, native_ctx = t.QWEN4_TARGET, memory = [(0, 30_000, 32_768)]
            )
            del llama._amd_apu_wants_unified_memory
            cmd = t.placement._launch(llama, gguf, n_ctx = 0)["cmd"]
            k, v, c = _kv(cmd)
            return {"k": k, "v": v, "ctx": c, "gate_calls": calls}
        except Exception:  # noqa: BLE001
            return {"error": traceback.format_exc()[-2000:], "gate_calls": calls}
        finally:
            mp.undo()

    obs["plan_real"] = plan("real")
    obs["plan_discrete"] = plan("discrete")
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
