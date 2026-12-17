#!/usr/bin/env python3
"""Probe: the real Windows adapter scan and HIP inventory behind the Strata GPU-order guard."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform}
    sys.path.insert(0, str(args.checkout / "studio" / "backend"))
    try:
        from core.inference import managed_engine as me
        from utils.hardware import hardware

        obs["module_file"] = me.__file__
        obs["has_guard"] = hasattr(me, "_windows_rows_matching_hip")
        obs["devices"] = [
            {"index": d.get("index"), "name": d.get("name")}
            for d in hardware.get_backend_visible_gpu_info().get("devices") or []
        ]
        if obs["has_guard"]:
            t = time.perf_counter()
            obs["adapter_names"] = me._windows_amd_adapter_names()
            obs["adapter_scan_s"] = round(time.perf_counter() - t, 3)
            usable = me._windows_rows_matching_hip()
            obs["usable"] = sorted(usable) if usable is not None else None
        try:
            obs["validate_load"] = me.validate_load("strata", SimpleNamespace(gpu_ids = None))
        except Exception as e:  # noqa: BLE001
            obs["validate_load_error"] = f"{type(e).__name__}: {e}"[:400]
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"[:400]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
