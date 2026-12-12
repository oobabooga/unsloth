"""Scratch plan-only scenario for #22854: Qwen4-35B-A3B UD-IQ3_XXS on a 16 GB ROCm card, 32 GB Windows host."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import pytest
_T = str(Path(__file__).resolve().parent)
sys.path.insert(0, _T)
import test_llama_cpp_placement as placement  # noqa
from test_llama_cpp_placement import _discrete_linux_host, _moe_cache_host, _pinned_host_ram  # noqa: F401
from test_spilled_moe_auto_context import _rocm_without_torch  # noqa
import core.inference.llama_cpp as lc  # noqa
from core.inference.llama_cpp import LlamaCppBackend  # noqa

GIB = 1024**3
OUT = os.environ["SCEN_OUT"]
QUANT = os.environ.get("SCEN_QUANT", "IQ3_XXS")
# Byte counts from the HF GGUF headers (shard 1 + per-layer table shard 2), GiB.
SHAPES = {
    "IQ3_XXS": dict(shard1=16.022, experts=13.625, embd=0.266),
    "IQ3_S": dict(shard1=17.023, experts=14.875, embd=0.326),
    "Q4_K_XL": dict(shard1=23.011, experts=20.438, embd=0.266),
}[QUANT]
PLE = 10.729
SIZE = (SHAPES["shard1"] + PLE) * GIB
TABLE = {"per_layer_token_embd.weight": int(PLE * GIB), "token_embd.weight": int(SHAPES["embd"] * GIB),
         "output.weight": int(0.389 * GIB)}
EXPERTS = int(SHAPES["experts"] * GIB)
TOTAL_MIB = int(os.environ.get("SCEN_TOTAL_MIB", "32660"))
WIN = os.environ.get("SCEN_WIN", "1") == "1"


@pytest.mark.parametrize("avail_gib", [int(x) for x in os.environ.get("SCEN_AVAILS", "12,14,16,18,20,22,24,26,28").split(",")])
def test_scenario(tmp_path, _moe_cache_host, monkeypatch, avail_gib):
    for name in ("LLAMA_MOE_CACHE_MATERIALIZE", "LLAMA_MOE_CACHE_DEVICE", "UNSLOTH_SPILLED_MOE_MTP_DRAFT_N_MAX"):
        monkeypatch.delenv(name, raising=False)
    if WIN:
        # Windows ROCm: the pin past the share cap is Linux-only, so the pin is refused.
        monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
    if os.environ.get("SCEN_LCSYS") == "win32":
        class _WinSys:
            platform = "win32"
            def __getattr__(self, name):
                return getattr(sys, name)
        monkeypatch.setattr(lc, "sys", _WinSys())
    if os.environ.get("SCEN_HIP_COPY") == "1":
        monkeypatch.setattr(lc, "_rocm_copies_mapped_experts", lambda: True, raising=False)
    monkeypatch.setattr(LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: TOTAL_MIB))
    _rocm_without_torch(monkeypatch, "hip_lib")
    monkeypatch.setattr(lc, "_llama_lib_reuses_pageable_moe_cache", lambda *a, **k: True, raising=False)
    monkeypatch.setattr(LlamaCppBackend, "_enumerated_gpu_devices",
                        classmethod(lambda cls, *a, **k: ["CPU", "ROCm0"]))
    lines = []
    real_info = lc.logger.info
    monkeypatch.setattr(lc.logger, "info", lambda msg, *a, **kw: lines.append(msg % a if a else str(msg)))
    fits_calls = []
    real_fits = getattr(LlamaCppBackend, "_rocm_expert_copy_fits", None)
    def fits(self, peak, experts, *a):
        r = real_fits(self, peak, experts, *a)
        fits_calls.append(dict(peak_gib=round(peak / GIB, 2), experts_gib=round(experts / GIB, 2), fits=r))
        return r
    if real_fits is not None:
        monkeypatch.setattr(LlamaCppBackend, "_rocm_expert_copy_fits", fits)
    env_seen = {}
    real = placement._launch
    def launch(*a, **k):
        got = real(*a, **k)
        env_seen.update(got.get("env") or {})
        return got
    monkeypatch.setattr(placement, "_launch", launch)
    backend, gguf = placement._moe_backend(tmp_path, size_gib=SIZE / GIB, memory=[(0, 15_400, 16_368)], moe=True)
    backend._context_length = 262144
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 6 * 1024
    backend._available_system_memory_mib = lambda: avail_gib * 1024
    backend._gguf_tensor_scan = lambda _p: ("qwen4exp", dict(TABLE), EXPERTS)
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary=None: caps
    cmd = placement._launch(backend, gguf, model_identifier="unsloth/Qwen4-35B-A3B-GGUF",
                            n_ctx=131072, cache_type_kv="q4_0", speculative_type="auto")["cmd"]
    cmd = [str(c) for c in cmd]
    def flag(name):
        return cmd[cmd.index(name) + 1] if name in cmd else None
    rec = dict(quant=QUANT, avail_gib=avail_gib, total_mib=TOTAL_MIB,
               materialize=env_seen.get("LLAMA_MOE_CACHE_MATERIALIZE"),
               moe_cache=flag("--moe-cache-mib"), cache_ram=flag("--cache-ram"), load_mode=flag("--load-mode"),
               ctx=flag("-c"), parallel=flag("--parallel"),
               peak_gib=(round(backend._host_peak_estimate_bytes / GIB, 2) if backend._host_peak_estimate_bytes else None),
               fits_calls=fits_calls,
               log=[l for l in lines if any(s in l for s in ("MoE cache", "Prompt cache", "Host RAM", "Load mode"))],
               rocm_past_share=getattr(backend, "_rocm_pin_past_share", None),
               argv=" ".join(cmd[1:]))
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
