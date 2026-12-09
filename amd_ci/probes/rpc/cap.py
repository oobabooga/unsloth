#!/usr/bin/env python3
"""Head tree: run diffusion_rocm_compile._probe(torch, 0) once in this fresh process, optionally with _cpu_limit
patched to return --cpus (so probe_compile_threads picks 1). Writes JSON to --out.

  python cap.py --root STUDIO_BACKEND --out FILE [--cpus 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--cpus", type = int, default = 0)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.root).resolve()))
    rec: dict = {"cpus_patch": a.cpus or None, "inductor_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR")}
    try:
        import torch
        from core.inference import diffusion_rocm_compile as rc

        rec["natural_cpu_limit"] = rc._cpu_limit()
        rec["natural_ram_mib"] = rc._available_ram_mib()
        rec["os_cpu_count"] = os.cpu_count()
        if a.cpus:
            rc._cpu_limit = lambda: a.cpus
        cfg = torch._inductor.config
        rec["inductor_compile_threads"] = rc._inductor_compile_threads(cfg)
        rec["probe_compile_threads"] = rc.probe_compile_threads(rec["inductor_compile_threads"])
        t0 = time.perf_counter()
        ok, why = rc._probe(torch, 0)
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        rec["ok"], rec["why"] = bool(ok), str(why)
        try:
            import psutil
            kids = psutil.Process().children(recursive = True)
            rec["child_processes_after"] = len(kids)
            rec["child_cmdlines"] = [" ".join(c.cmdline())[:160] for c in kids[:5]]
        except Exception as exc:  # noqa: BLE001
            rec["child_processes_after"] = repr(exc)[:200]
    except Exception as exc:  # noqa: BLE001
        rec["error"] = repr(exc)[:1500]
        rec["traceback"] = traceback.format_exc()[-4000:]
    Path(a.out).write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
