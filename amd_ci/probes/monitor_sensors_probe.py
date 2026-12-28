#!/usr/bin/env python3
"""Probe: what the Live monitor reads from this machine's real sensors. Observes only."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time
import traceback
from pathlib import Path

KEYS = ("name", "index_kind", "gpu_utilization_pct", "temperature_c", "power_draw_w", "power_limit_w",
        "vram_used_gb", "vram_total_gb")


def rows(info):
    return [{k: d.get(k) for k in KEYS} for d in (info or {}).get("devices") or []]


def linux_gpus():
    root = Path("/sys/bus/pci/devices")
    found = []
    for dev in sorted(root.iterdir()) if root.is_dir() else []:
        with contextlib.suppress(OSError):
            if (dev / "vendor").read_text().strip() == "0x1002" and (dev / "class").read_text().startswith("0x03"):
                found.append(dev.name)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform, "errors": {}}
    sys.path.insert(0, str(args.checkout / "studio" / "backend"))

    def step(name, fn):
        begun = time.perf_counter()
        try:
            obs[name] = fn()
        except Exception:  # noqa: BLE001
            obs["errors"][name] = traceback.format_exc()[-1500:]
        obs.setdefault("ms", {})[name] = round((time.perf_counter() - begun) * 1000, 1)

    import utils.hardware.hardware as hw

    try:
        from utils.hardware import gpu_sensors
    except ImportError:
        gpu_sensors = None
    obs["file"] = hw.__file__
    sensors = gpu_sensors.card_sensors if gpu_sensors else contextlib.nullcontext
    step("device", lambda: str(hw.detect_hardware()))
    obs["is_rocm"] = bool(hw.IS_ROCM)

    def visible():
        with sensors():
            return rows(hw.get_visible_gpu_utilization())

    step("with_smi", visible)
    real_smi = hw._smi_visible_utilization
    hw._smi_visible_utilization = lambda spec: None
    step("without_smi", visible)
    step("without_smi_again", visible)
    hw._smi_visible_utilization = real_smi

    def vulkan():
        if sys.platform == "win32":
            cards = [(r["name"], None) for r in hw._windows_amd_adapter_records_by_luid().values()]
        else:
            cards = [("AMD Radeon Graphics (RADV STRIX_HALO)", bdf) for bdf in linux_gpus()]
        info = {"devices": [{"index": i, "index_kind": "vulkan", "name": n, **({"pci_id": p} if p else {})}
                            for i, (n, p) in enumerate(cards)]}
        if gpu_sensors:
            gpu_sensors.fill_vulkan_devices(info)
        return rows(info)

    step("vulkan", vulkan)
    step("vulkan_again", vulkan)

    def payload():
        import main as app

        gpu, inference = app._get_cached_system_gpu_info(logging.getLogger("probe"), max_age_s=0)
        return {"gpu": rows(gpu), "inference": rows(inference), "backends": [gpu.get("backend"), inference.get("backend")]}

    step("api_payload", payload)

    import psutil
    from routes import system_live

    step("cpu_name", system_live.cpu_name)
    step("disk", lambda: system_live._read_disk(psutil))
    step("network", lambda: system_live._read_network(psutil))
    total = psutil.disk_io_counters()
    obs["psutil_disk_total"] = [total.read_bytes, total.write_bytes] if total else None
    obs["disks"] = sorted((psutil.disk_io_counters(perdisk=True) or {}))
    obs["nics"] = sorted(psutil.net_io_counters(pernic=True) or {})
    args.out.write_text(json.dumps(obs, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
