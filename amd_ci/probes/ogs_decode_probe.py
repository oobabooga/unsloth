#!/usr/bin/env python3
"""Probe: on this checkout, which MXFP4 decode path does a GPT-OSS-20B-shaped expert layer take on gfx1151,
is it correct vs the dequantized experts, and how fast are fused / matmul_ogs / dequant. Observes only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path


def ensure_triton_kernels(obs):
    try:
        import triton_kernels  # noqa: F401
        obs["tk_install"] = "preinstalled"
        return
    except Exception:
        pass
    import triton
    major, minor = triton.__version__.split(".")[:2]
    ref = f"release/{major}.{minor}.x"
    spec = f"triton_kernels @ git+https://github.com/triton-lang/triton.git@{ref}#subdirectory=python/triton_kernels"
    for cmd in ([sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable, "--no-deps", spec],
                ["uv", "pip", "install", "--python", sys.executable, "--no-deps", spec],
                [sys.executable, "-m", "pip", "install", "--no-deps", spec]):
        try:
            r = subprocess.run(cmd, capture_output = True, text = True, timeout = 900)
        except Exception as e:  # noqa: BLE001
            obs.setdefault("tk_install_errors", []).append(f"{cmd[:3]}: {e}")
            continue
        if r.returncode == 0:
            obs["tk_install"] = f"installed {ref}"
            return
        obs.setdefault("tk_install_errors", []).append(f"{cmd[:3]} rc {r.returncode}: {r.stderr[-400:]}")
    obs["tk_install"] = "failed"


def build_layer(torch, transformers, E, H, I, top_k, device):
    from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam
    config = transformers.GptOssConfig(
        vocab_size = 128, hidden_size = H, intermediate_size = I, num_hidden_layers = 1,
        num_attention_heads = 8, num_key_value_heads = 2, head_dim = 64, num_local_experts = E,
        num_experts_per_tok = top_k, layer_types = ["full_attention"], max_position_embeddings = 128,
    )
    torch.manual_seed(0)
    model = transformers.GptOssForCausalLM(config).to(torch.bfloat16).to(device)
    experts = model.model.layers[0].mlp.experts

    def packed(N, K, seed):
        g = torch.Generator().manual_seed(seed)
        blocks = torch.randint(0, 256, (E, N, K // 32, 16), dtype = torch.uint8, generator = g)
        scales = torch.randint(118, 125, (E, N, K // 32), dtype = torch.uint8, generator = g)
        return Mxfp4ExpertParam(blocks.to(device), mxfp4_scales = scales.to(device))

    experts.gate_up_proj = packed(2 * I, H, 11)
    experts.down_proj = packed(H, I, 12)
    return model, experts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    sys.path.insert(0, str(args.checkout))

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    try:
        ensure_triton_kernels(obs)
        import torch
        import transformers
        import triton
        obs.update(torch = torch.__version__, hip = torch.version.hip, triton = triton.__version__,
                   transformers = transformers.__version__, gpu_available = torch.cuda.is_available())
        dev = torch.device("cuda", 0)
        obs["arch"] = torch.cuda.get_device_properties(dev).gcnArchName
        import unsloth_zoo
        from unsloth_zoo import triton_kernels_compat as tkc
        from unsloth_zoo.temporary_patches import gpt_oss
        obs["zoo_file"] = unsloth_zoo.__file__
        obs["tk_backend"] = tkc.selected_triton_kernels()
        obs["matmul_ogs_available"] = tkc.matmul_ogs_available(dev)
        obs["gate_has_arch_helper"] = hasattr(tkc, "_matmul_ogs_device_supported")

        model, experts = build_layer(torch, transformers, 32, 2880, 2880, 4, dev)
        mlp = model.model.layers[0].mlp
        obs["fused_decode_enabled"] = bool(gpt_oss._mxfp4_fused_decode_enabled(experts.gate_up_proj, torch.bfloat16))

        launches = {"ogs": 0}
        original = gpt_oss._ogs_weight

        def counted(*a, **k):
            launches["ogs"] += 1
            return original(*a, **k)

        gpt_oss._ogs_weight = counted

        packed = experts.gate_up_proj, experts.down_proj
        g = torch.Generator(device = dev).manual_seed(13)
        inputs = {t: torch.randn(t, 1, 2880, device = dev, dtype = torch.bfloat16, generator = g) for t in (1, 8, 64)}

        experts.gate_up_proj = torch.nn.Parameter(packed[0].dequantize(), requires_grad = False)
        experts.down_proj = torch.nn.Parameter(packed[1].dequantize(), requires_grad = False)
        with torch.no_grad():
            want = {t: gpt_oss.moe_forward_inference_bf16(mlp, h).float() for t, h in inputs.items()}
        experts.gate_up_proj, experts.down_proj = packed

        modes = {
            "auto": {},
            "ogs_forced": {"UNSLOTH_MXFP4_OGS": "1"},
            "fused_off": {"UNSLOTH_MXFP4_FUSED_GEMM": "dequant"},
            "fused_off_ogs_off": {"UNSLOTH_MXFP4_FUSED_GEMM": "dequant", "UNSLOTH_MXFP4_OGS": "0"},
        }
        obs["modes"] = {}
        for name, env in modes.items():
            m = obs["modes"][name] = {"env": env}
            saved = {k: os.environ.get(k) for k in ("UNSLOTH_MXFP4_OGS", "UNSLOTH_MXFP4_FUSED_GEMM")}
            for k in saved:
                os.environ.pop(k, None)
            os.environ.update(env)
            gpt_oss._OGS_FAILED.clear()
            try:
                launches["ogs"] = 0
                with torch.no_grad():
                    errs = {}
                    for t, h in inputs.items():
                        out = gpt_oss.moe_forward_inference_bf16(mlp, h).float()
                        errs[t] = ((out - want[t]).norm() / want[t].norm()).item()
                        m.setdefault("finite", True)
                        m["finite"] = m["finite"] and bool(torch.isfinite(out).all())
                    m["rel_err"] = errs
                    m["ogs_launches"] = launches["ogs"]
                    m["ogs_failed_latched"] = bool(gpt_oss._OGS_FAILED)
                    times = {}
                    for t, h in inputs.items():
                        for _ in range(3):
                            gpt_oss.moe_forward_inference_bf16(mlp, h)
                        torch.cuda.synchronize()
                        samples = []
                        for _ in range(10):
                            t0 = time.perf_counter()
                            gpt_oss.moe_forward_inference_bf16(mlp, h)
                            torch.cuda.synchronize()
                            samples.append((time.perf_counter() - t0) * 1e3)
                        samples.sort()
                        times[t] = {"median_ms": samples[5], "min_ms": samples[0], "max_ms": samples[-1]}
                    m["times"] = times
            except Exception as e:  # noqa: BLE001
                m["error"] = f"{type(e).__name__}: {e}"
                m["traceback"] = traceback.format_exc()[-2000:]
            finally:
                for k in saved:
                    os.environ.pop(k, None)
                    if saved[k] is not None:
                        os.environ[k] = saved[k]
            dump()
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
