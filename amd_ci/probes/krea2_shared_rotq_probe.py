#!/usr/bin/env python3
"""Krea-2 shared rotq probe (unslothai/unsloth#23482): a 2-block Krea-2 in bf16 on the GPU, every block Linear a
real NativeWeightOnlyLinear (int8, W8A8, ConvRot g256) on the real RDNA kernels. Counts rdna.rotq / rdna.w8a8_mm
calls and hashes the output, with Studio's Krea-2 prefix K/V + text trim installed, default and kill switch.

  python krea2_shared_rotq_probe.py --state base --checkout states/base --out obs.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

TEXT, GRID, LAYERS, DIM, BLOCKS = 40, 16, 3, 32, 2
KILL = "UNSLOTH_DIFFUSION_KREA2_SHARED_ROTQ"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    obs: dict = {"state": a.state}
    try:
        sys.path.insert(0, str(Path(a.checkout).resolve() / "studio" / "backend"))
        import torch
        import diffusers

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu_available"] = bool(torch.cuda.is_available())
        obs["arch"] = torch.cuda.get_device_properties(0).gcnArchName if obs["gpu_available"] else None
        obs["diffusers"] = diffusers.__version__
        from core.inference import diffusion_krea2_prefix_kv as pkv
        from core.inference import diffusion_krea2_text_trim as trim
        from core.inference import diffusion_native_quant as nq
        from core.inference import diffusion_native_w8a8_rdna as rdna

        obs["pkv_file"] = pkv.__file__
        obs["has_shared_rotq"] = hasattr(pkv, "shared_rotq_enabled")
        trim.BUCKET = 8
        counts = {"rotq": 0, "mm": 0}
        real_rotq, real_mm = rdna.rotq, rdna.w8a8_mm

        def rotq(*args, **kw):
            counts["rotq"] += 1
            return real_rotq(*args, **kw)

        def w8a8_mm(*args, **kw):
            counts["mm"] += 1
            return real_mm(*args, **kw)

        rdna.rotq, rdna.w8a8_mm = rotq, w8a8_mm
        dev = torch.device("cuda")
        torch.manual_seed(7)
        model = diffusers.Krea2Transformer2DModel(
            in_channels = 8, num_layers = BLOCKS, attention_head_dim = 128, num_attention_heads = 4,
            num_key_value_heads = 2, intermediate_size = 1024, timestep_embed_dim = 16, text_hidden_dim = DIM,
            num_text_layers = LAYERS, text_num_attention_heads = 2, text_num_key_value_heads = 2,
            text_intermediate_size = 32, num_layerwise_text_blocks = 1, num_refiner_text_blocks = 1,
            axes_dims_rope = (32, 48, 48),
        ).eval().to(dev, torch.bfloat16)
        cls = nq.native_linear_class()
        rdna_flags = []
        for blk in model.transformer_blocks:
            for owner, names in ((blk.attn, ("to_q", "to_k", "to_v", "to_gate")), (blk.ff, ("gate", "up", "down"))):
                for n in names:
                    q = cls(getattr(owner, n), nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
                    rdna_flags.append(bool(q._rdna))
                    setattr(owner, n, q)
            q = cls(blk.attn.to_out[0], nq.NATIVE_INT8, act_int8 = True, rot_group = 256)
            rdna_flags.append(bool(q._rdna))
            blk.attn.to_out[0] = q
        obs["linears"] = len(rdna_flags)
        obs["linears_rdna"] = sum(rdna_flags)

        def inputs(valid_rows):
            g = torch.Generator().manual_seed(1 + sum(valid_rows))
            b = len(valid_rows)
            mask = torch.zeros(b, TEXT, dtype = torch.bool)
            for i, n in enumerate(valid_rows):
                mask[i, :n] = True
                mask[i, TEXT - 3 :] = True
            pos = diffusers.Krea2Pipeline.prepare_position_ids(TEXT, GRID, GRID, torch.device("cpu"))
            return {
                "hidden_states": torch.randn(b, GRID * GRID, 8, generator = g).to(dev, torch.bfloat16),
                "encoder_hidden_states": torch.randn(b, TEXT, LAYERS, DIM, generator = g).to(dev, torch.bfloat16),
                "timestep": torch.full((b,), 0.5).to(dev, torch.bfloat16),
                "position_ids": pos.to(dev),
                "encoder_attention_mask": mask.to(dev),
                "return_dict": False,
            }

        class _Pipe:
            def __init__(self, t):
                self.transformer = t

        runs = {}
        for mode in ("killswitch", "default", "default_repeat"):
            m = copy.deepcopy(model)
            if mode == "killswitch":
                os.environ[KILL] = "0"
            else:
                os.environ.pop(KILL, None)
            n = pkv.install(m)
            trim.install_for_pipe(_Pipe(m))
            counts["rotq"] = counts["mm"] = 0
            hashes = []
            with torch.no_grad():
                for rows in ((6,), (6, 20)):
                    y = m(**inputs(rows))[0]
                    torch.cuda.synchronize()
                    hashes.append(hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest())
                    finite = bool(torch.isfinite(y).all())
            runs[mode] = {"installed_blocks": n, "rotq": counts["rotq"], "mm": counts["mm"], "hashes": hashes,
                          "finite": finite,
                          "proc_flag": [bool(getattr(b.attn.processor, "_unsloth_shared_rotq", False))
                                        for b in m.transformer_blocks]}
            trim.uninstall(m)
            if hasattr(pkv, "uninstall_swiglu_shared"):
                pkv.uninstall_swiglu_shared(m)
            del m
        os.environ.pop(KILL, None)
        obs["runs"] = runs
    except Exception:  # noqa: BLE001
        obs["error"] = traceback.format_exc()
    a.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
