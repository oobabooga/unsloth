#!/usr/bin/env python3
"""Probe: Studio's Automatic multi-card selection on a real ROCm host, per checkout. Each case runs in a fresh child
(the masks are process-wide): device count, per-card integrated status, automatic_selection_and_reason(None), and the
replica card room for cuda:0. Observes only."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_CHILD = r'''
import json, os, sys, traceback
sys.path.insert(0, sys.argv[1])
out = {}
try:
    import torch
    out["torch_hip"] = getattr(torch.version, "hip", None)
    out["device_count"] = int(torch.cuda.device_count())
    from utils.hardware import hardware as hw
    out["device"] = str(hw.get_device())
    out["is_rocm"] = bool(hw.IS_ROCM)
    out["parent_visible"] = list(hw.get_parent_visible_gpu_ids())
    from core.inference.host_pinning import device_integrated_status
    out["integrated"] = [device_integrated_status(i) for i in range(out["device_count"])]
    from core.inference.diffusion_multigpu import automatic_selection_and_reason
    sel, why = automatic_selection_and_reason(None)
    out["selection"] = None if sel is None else {"primary": int(sel.primary), "secondaries": [int(o) for o in sel.secondaries]}
    out["reason"] = why
    from core.inference import diffusion_card_replicas as cr
    fn = getattr(cr, "replica_card_limit_mib", None)
    if fn is None:
        from core.inference.sd_cpp_multigpu import card_limit_mib as fn
    out["card0_room_mib"] = fn(0)
except Exception:
    out["error"] = traceback.format_exc()[-1500:]
open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(out))
'''

CASES = {
    "default": {},
    "hip_mask_one": {"HIP_VISIBLE_DEVICES": "0"},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    args = ap.parse_args()
    backend = args.checkout / args.subdir
    obs: dict = {"state": args.state, "python": sys.executable,
                 "spoofed": os.environ.get("AMD_CI_SPOOFED_DEVICES"), "cases": {}}
    with tempfile.TemporaryDirectory() as td:
        for name, extra in CASES.items():
            res = Path(td) / f"{name}.json"
            env = dict(os.environ, **extra)
            try:
                r = subprocess.run([sys.executable, "-c", _CHILD, str(backend), str(res)], cwd = backend, env = env,
                                   capture_output = True, text = True, timeout = 600)
                run = json.loads(res.read_text(encoding = "utf-8")) if res.is_file() else {}
                if r.returncode != 0 or not run:
                    run.setdefault("error", f"rc={r.returncode} stderr={r.stderr[-600:]}")
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                run = {"error": f"{type(e).__name__}: {e}"[:400]}
            obs["cases"][name] = run
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
