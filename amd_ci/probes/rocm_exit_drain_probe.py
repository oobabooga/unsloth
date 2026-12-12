#!/usr/bin/env python3
"""Probe: what torch build identity does this Windows ROCm venv carry, and does the checkout's exit drain engage?"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform, "python": sys.version.split()[0]}
    sys.path.insert(0, str(args.checkout / "studio" / "backend"))
    try:
        import torch

        obs["torch_version"] = str(torch.__version__)
        obs["torch_file"] = torch.__file__
        obs["version_hip"] = getattr(torch.version, "hip", None)
        obs["version_cuda"] = getattr(torch.version, "cuda", None)
        obs["cuda_available"] = bool(torch.cuda.is_available())
        if obs["cuda_available"]:
            torch.ones(1, device = "cuda").add_(1)
            obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        obs["cuda_initialized"] = bool(torch.cuda.is_initialized())
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    try:
        from utils import gpu_exit_drain as d

        obs["drain_file"] = d.__file__
        obs["drain_engages"] = d._hip_torch() is not None
        synced: list = []
        terminated: list = []
        d._synchronize_all = lambda t: synced.append(t.cuda.device_count())
        d._terminate_current_process = terminated.append
        d.drain_gpu_before_exit(0)
        obs["drain_synced"] = bool(synced)
        obs["drain_terminated"] = terminated
    except Exception as e:  # noqa: BLE001
        obs["drain_error"] = f"{type(e).__name__}: {e}"
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    print(json.dumps(obs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
