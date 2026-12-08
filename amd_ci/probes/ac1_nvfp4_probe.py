#!/usr/bin/env python3
"""Probe: NVFP4 QAT on a ROCm GPU (gfx1151 has no FP4 tensor cores). Observes only; JSON to --out.

Per state: imports this checkout's unsloth, builds a tiny bf16 GPU model and calls
unsloth.models._utils._prepare_model_for_qat(model, "nvfp4"), recording whether it refuses (and with what). When the
checkout carries unsloth/kernels/nvfp4_amax_cache.py, records the cache stats after the attempt (expected untouched
when refused), then drives cached_weight_amax directly on a GPU parameter with a plain torch amax: second call a hit,
an optimizer step clears it, UNSLOTH_NVFP4_AMAX_CACHE=0 bypasses it, values bitwise equal to the uncached amax.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
obs: dict = {"state": a.state, "checks": {}, "metrics": {}, "info": {}}


def save():
    a.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


def check(name, ok, detail = "", head_required = False):
    obs["checks"][name] = {"ok": ok, "detail": str(detail)[:1500], "head_required": head_required}


try:
    import torch
    obs["gpu"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                  "available": torch.cuda.is_available(),
                  "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}
    dev = os.environ.get("AC1_DEV", "cuda")
    try:
        import torchao
        obs["info"]["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        obs["info"]["torchao"] = f"absent: {type(e).__name__}: {e}"
    import unsloth  # noqa: F401
    from unsloth.models import _utils as U
    obs["info"]["unsloth_file"] = getattr(unsloth, "__file__", None)
    has_cache = (Path(a.checkout) / "unsloth" / "kernels" / "nvfp4_amax_cache.py").is_file()
    obs["info"]["amax_cache_module_present"] = has_cache
    C = None
    if has_cache:
        from unsloth.kernels import nvfp4_amax_cache as C
        obs["info"]["cache_stats_before"] = C.nvfp4_amax_cache_stats()

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(256, 256, bias = False)
            self.up_proj = torch.nn.Linear(256, 512, bias = False)
            self.down_proj = torch.nn.Linear(512, 256, bias = False)
            self.lm_head = torch.nn.Linear(256, 1024, bias = False)

        def forward(self, x):
            return self.lm_head(self.down_proj(torch.relu(self.up_proj(self.q_proj(x)))))

    model = Tiny().to(dev, torch.bfloat16)
    try:
        U._prepare_model_for_qat(model, "nvfp4")
        x = torch.randn(4, 256, device = dev, dtype = torch.bfloat16, requires_grad = True)
        y = model(x).float().sum()
        y.backward()
        obs["info"]["nvfp4_prepare"] = "accepted, forward+backward ran"
        check("nvfp4 QAT on gfx1151: refused at prepare time or runs finite", bool(torch.isfinite(y)),
              f"accepted; loss {float(y)}", head_required = True)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        obs["info"]["nvfp4_prepare"] = msg[:1500]
        clean = isinstance(e, (RuntimeError, ImportError)) and ("nvfp4" in str(e).lower() or "torchao" in str(e).lower())
        check("nvfp4 QAT on gfx1151: refused at prepare time or runs finite", clean, msg, head_required = True)
    if C is not None:
        st = C.nvfp4_amax_cache_stats()
        obs["info"]["cache_stats_after_prepare"] = st
        check("amax cache untouched by the refused/accepted prepare", st.get("entries", 0) == 0 or
              obs["info"]["nvfp4_prepare"].startswith("accepted"), st, head_required = True)
        # direct cache semantics on a GPU parameter
        calls = [0]

        def amax_fn(t):
            calls[0] += 1
            return t.detach().abs().amax().float()

        p = torch.nn.Parameter(torch.randn(8, 64, 128, device = dev, dtype = torch.bfloat16))
        opt = torch.optim.SGD([p], lr = 0.1)
        a1 = C.cached_weight_amax(p, amax_fn)
        a2 = C.cached_weight_amax(p, amax_fn)
        hit = calls[0] == 1 and torch.equal(a1, a2) and torch.equal(a1, p.detach().abs().amax().float())
        p.grad = torch.ones_like(p)
        opt.step()
        a3 = C.cached_weight_amax(p, amax_fn)
        cleared = calls[0] == 2 and torch.equal(a3, p.detach().abs().amax().float())
        os.environ["UNSLOTH_NVFP4_AMAX_CACHE"] = "0"
        C.cached_weight_amax(p, amax_fn)
        C.cached_weight_amax(p, amax_fn)
        off = calls[0] == 4
        os.environ.pop("UNSLOTH_NVFP4_AMAX_CACHE")
        stats = C.nvfp4_amax_cache_stats()
        obs["info"]["cache_stats_direct"] = stats
        check("cached_weight_amax on a ROCm parameter: hit, cleared by optimizer.step, env=0 bypasses, bitwise equal",
              hit and cleared and off, f"calls {calls[0]}, hit {hit}, cleared {cleared}, off {off}, stats {stats}",
              head_required = True)
        C.clear_nvfp4_amax_cache()
except Exception as e:  # noqa: BLE001
    obs["fatal"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
save()
