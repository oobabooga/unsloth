#!/usr/bin/env python3
"""The RDNA tier decisions of one Studio tree on this GPU, in a fresh process (observes only).

Order matters: the tier reasons first (the head's Windows path runs the regional compile probe inside them; the base
never does), then the probe itself, then the reasons again (a probe result is cached per card).

  python decisions.py --root STUDIO_BACKEND --out decisions.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import types
from pathlib import Path

FAMILIES = ("flux.3-klein", "qwen-image-2.1", "qwen-image", "z-image", "ltx-2.5")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.root).resolve()))
    res: dict = {"platform": sys.platform}

    def save():
        Path(a.out).write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")

    try:
        import logging

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        import torch

        # as Studio does: the inference module installs the Windows ROCm torchao stub before anything imports torchao
        from core.inference import diffusion as _studio_diffusion  # noqa: F401
        from core._torchao_stub import is_stubbed

        res["torchao_stubbed"] = bool(is_stubbed("torchao"))
        res["torch"] = torch.__version__
        res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        from core.inference import diffusion_native_quant as nq
        from core.inference import diffusion_rocm_compile as rc
        from core.inference import diffusion_transformer_quant as tq
        from core.inference.diffusion_speed import torch_compile_runtime_available

        target = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16, ordinal = 0, backend = "rocm",
                                       supports_default_torch_compile = True)
        res["torch_compile_runtime_available"] = bool(torch_compile_runtime_available())
        res["rocm_rdna_w8a8_ready"] = bool(nq.rocm_rdna_w8a8_ready(0))
        res["native_quant_host"] = bool(tq.native_quant_host(target))
        res["probe_known_before"] = rc.rocm_block_compile_known(0)
        res["compile_setting"] = rc.rocm_compile_setting()
        from core.inference import diffusion_native_w8a8_rdna as rdna
        t0 = time.time()
        res["rdna_triton_prepare"] = bool(rdna.prepare(torch.device("cuda", 0)))
        res["rdna_triton_prepare_s"] = round(time.time() - t0, 2)
        res["rdna_state"] = rdna.state()

        def reasons() -> dict:
            out = {}
            for fam in FAMILIES:
                eager = getattr(tq, "rdna_eager_w8a8_reason", None)
                out[fam] = {"auto_w8a8": tq.rdna_auto_w8a8_reason(target, fam),
                            "explicit_int8": tq.rdna_explicit_int8_reason(target, fam),
                            "explicit_w8a8": tq.rdna_explicit_w8a8_reason(target, fam),
                            "eager_w8a8": eager(target, fam) if eager is not None else "absent"}
            return out

        t0 = time.time()
        res["reasons_first"] = reasons()
        res["reasons_first_s"] = round(time.time() - t0, 2)
        res["probe_known_after_reasons"] = rc.rocm_block_compile_known(0)
        save()
        t0 = time.time()
        ok, why = rc.rocm_block_compile_probe(0)
        res["compile_probe"] = {"ok": ok, "why": why, "seconds": round(time.time() - t0, 2)}
        res["reasons_after_probe"] = reasons()
        # the hosted int8 ConvRot source a ROCm int8 seed finds (inside the native-read scope where the tree has it)
        from core.inference import diffusion_denoiser_prequant as DP
        from core.inference import diffusion_rocm_hosted_int8 as RH
        from core.inference.diffusion_families import detect_family
        scope = getattr(RH, "rocm_native_read_scope", None)
        res["has_native_read_scope"] = scope is not None
        res["hosted_source"] = {}
        for repo, name in (("unsloth/flux-3-image-klein", "flux.3-klein"), ("Qwen/Qwen-Image-2.1", "qwen-image-2.1")):
            fam = detect_family(repo, override = name)
            try:
                import contextlib
                ctx = scope(target, "int8") if scope is not None else contextlib.nullcontext()
                with ctx:
                    src = DP.denoiser_prequant_source(fam, "int8", base_repo = repo)
                res["hosted_source"][name] = None if src is None else f"{src.location}/{src.filename}"
            except Exception as exc:  # noqa: BLE001
                res["hosted_source"][name] = f"error {exc!r}"[:200]
        res["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        res["verdict"] = "error"
        res["error"] = repr(exc)[:1000]
        res["traceback"] = traceback.format_exc()[-4000:]
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
