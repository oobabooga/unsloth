#!/usr/bin/env python3
"""Observe Studio's fast_upload on this device: ring engagement, byte identity, stock vs fast_upload copy time,
and (Windows, db active) the background MIOpen conv warm-up. Observes only; criteria judge."""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path


class _Rec(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--gib", type = float, default = 4.0)
    ap.add_argument("--repeats", type = int, default = 3)
    a = ap.parse_args()
    obs: dict = {"state": a.state, "platform": sys.platform}
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    sys.path.insert(0, backend)
    os.environ.setdefault("UNSLOTH_STUDIO_HOME", str(a.out.parent / f"studio_home_{a.state}"))
    log = logging.getLogger("probe")
    log.setLevel(logging.INFO)
    rec = _Rec()
    log.addHandler(rec)
    try:
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu_available"] = torch.cuda.is_available()
        if obs["gpu_available"]:
            obs["arch"] = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""))
        from core.inference import diffusion_fast_load as fl
        from core.inference import diffusion_rocm_miopen_db as miodb
        from core.inference import host_pinning

        obs["fast_load_file"] = fl.__file__
        obs["integrated"] = host_pinning.rocm_is_integrated(torch.device("cuda", 0))
        obs["pinning_allowed"] = host_pinning.host_pinning_allowed(torch.device("cuda", 0))

        # Warm-up first: MIOpen reads its user db on the process's first conv.
        obs["db_seeded"] = bool(miodb.seed_process(torch.device("cuda", 0), log))
        obs["has_warmup"] = hasattr(miodb, "start_conv_warmup")
        if obs["has_warmup"]:
            obs["warm_started"] = bool(miodb.start_conv_warmup(torch.device("cuda", 0), log))
            for t in threading.enumerate():
                if t.name == getattr(miodb, "WARM_THREAD", ""):
                    t.join(120)

        from safetensors import safe_open
        from safetensors.torch import save_file

        g = torch.Generator().manual_seed(0)
        sizes = [4096 * 4096, 4096 * 1024, 3072 * 3072, 128 * 4096, 4096]
        cpu, total, i = {}, 0, 0
        while total < a.gib * 2**30:
            n = sizes[i % len(sizes)]
            cpu[f"w{i}"] = torch.randint(-(2**15), 2**15 - 1, (n,), generator = g, dtype = torch.int16).view(torch.bfloat16)
            total += 2 * n
            i += 1
        path = a.out.parent / f"ring_probe_{a.state}.safetensors"
        save_file(cpu, str(path))
        obs["staged_gib"] = total / 2**30
        obs["n_tensors"] = len(cpu)
        keys = list(cpu)

        def module():
            # Fresh mmap per run: weights fault in on the copy, as in a real pipeline load.
            m = torch.nn.Module()
            with safe_open(str(path), framework = "pt") as f:
                for k in keys:
                    m.register_parameter(k, torch.nn.Parameter(f.get_tensor(k), requires_grad = False))
            return m

        def run(fast: bool):
            m = module()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            engaged = None
            if fast:
                with fl.fast_upload([m], "cuda", logger = log) as n:
                    engaged = n
                    m.to("cuda")
            else:
                m.to("cuda")
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            same = all(torch.equal(getattr(m, k).cpu().view(torch.int16), cpu[k].view(torch.int16)) for k in keys)
            ondev = all(p.device.type == "cuda" for p in m.parameters())
            del m
            torch.cuda.empty_cache()
            return dt, engaged, same, ondev

        stock, fast, engaged, ident = [], [], [], []
        run(False)  # warm the allocator / HIP context once, untimed
        for i in range(a.repeats):
            for kind in (("stock", "fast") if i % 2 == 0 else ("fast", "stock")):
                dt, e, same, ondev = run(kind == "fast")
                (fast if kind == "fast" else stock).append(dt)
                if kind == "fast":
                    engaged.append(e)
                ident.append(bool(same and ondev))
        path.unlink(missing_ok = True)
        obs.update(stock_s = stock, fast_s = fast, engaged = engaged, identical = all(ident),
                   stock_median = statistics.median(stock), fast_median = statistics.median(fast))
    except Exception as exc:  # noqa: BLE001
        obs["error"] = f"{type(exc).__name__}: {exc}"
        obs["traceback"] = traceback.format_exc()[-3000:]
    obs["log"] = rec.lines[-40:]
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
