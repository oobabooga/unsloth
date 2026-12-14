#!/usr/bin/env python3
"""Probe (PR 19551): the GPU budget Studio plans with on a shared-pool AMD APU, read twice: as the host is,
and with host RAM ballast so MemAvailable drops below HIP free and the shared-pool cap engages. Records every
input the cap used (HIP free, MemAvailable, carve-out credits) as the backend saw them, plus raw sysfs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

MIB = 1024 * 1024


def sysfs_cards() -> list:
    out = []
    root = "/sys/class/drm"
    if not os.path.isdir(root):
        return out
    for e in sorted(os.listdir(root)):
        if not (e.startswith("card") and e[4:].isdigit()):
            continue
        d = os.path.join(root, e, "device")
        rec = {"card": e}
        for k in ("vendor", "device", "mem_info_vram_total", "mem_info_vram_used", "mem_info_gtt_total",
                  "mem_info_gtt_used"):
            try:
                with open(os.path.join(d, k), encoding = "utf-8") as fh:
                    rec[k] = fh.read().strip()
            except OSError:
                pass
        out.append(rec)
    return out


def meminfo_available_mib():
    try:
        with open("/proc/meminfo", encoding = "utf-8") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        return None


def measure(B, mod, hwmod) -> dict:
    rec: dict = {"avail": [], "reserve_in": [], "hip": [], "win_credit": [], "linux_credit": []}
    saved = {}

    def spy_static(name, key):
        orig = getattr(B, name, None)
        if orig is None:
            return
        saved[name] = B.__dict__[name]

        def w(*a, **k):
            v = orig(*a, **k)
            rec[key].append(v)
            return v

        setattr(B, name, staticmethod(w))

    spy_static("_available_system_memory_mib", "avail")
    spy_static("_windows_apu_carve_out_free_mib", "win_credit")
    spy_static("_linux_apu_carve_out_free_mib", "linux_credit")
    orig_res = mod._apply_igpu_host_reserve_mib

    def res(raw, flag, *a, **k):
        rec["reserve_in"].append([raw, bool(flag)])
        return orig_res(raw, flag, *a, **k)

    mod._apply_igpu_host_reserve_mib = res
    orig_tm = hwmod.trusted_mem_get_info

    def tm(i):
        v = orig_tm(i)
        rec["hip"].append([int(v[0]) // MIB, int(v[1]) // MIB])
        return v

    hwmod.trusted_mem_get_info = tm
    try:
        rec["result"] = [list(x) for x in B._get_gpu_memory_torch(None, True)]
    except Exception:
        rec["error"] = traceback.format_exc()[-1500:]
    finally:
        mod._apply_igpu_host_reserve_mib = orig_res
        hwmod.trusted_mem_get_info = orig_tm
        for n, v in saved.items():
            setattr(B, n, v)
    rec["meminfo_available_after"] = meminfo_available_mib()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform, "sysfs": sysfs_cards()}
    try:
        import torch

        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        p = torch.cuda.get_device_properties(0)
        obs["arch"] = getattr(p, "gcnArchName", None)
        f, t = torch.cuda.mem_get_info(0)
        obs["torch_free_mib"], obs["torch_total_mib"] = f // MIB, t // MIB
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"
    backend = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend))
    try:
        import core.inference.llama_cpp as mod
        import utils.hardware as hwmod

        B = mod.LlamaCppBackend
        obs["backend_file"] = mod.__file__
        obs["has_linux_reader"] = hasattr(B, "_linux_apu_carve_out_free_mib")
        obs["unified_ids"] = sorted(B._rocm_unified_memory_gpu_ids())
        if obs["has_linux_reader"]:
            obs["linux_reader_direct"] = B._linux_apu_carve_out_free_mib()
        obs["natural"] = measure(B, mod, hwmod)
        # Ballast: push MemAvailable below HIP free so the shared-pool cap runs, leaving >= 12 GiB.
        avail = B._available_system_memory_mib() or 0  # cgroup-aware, as the cap reads it
        hip_free = obs.get("torch_free_mib") or 0
        need = avail - hip_free + 8192
        obs["ballast_plan_mib"] = {"avail": avail, "hip_free": hip_free, "need": need}
        ballast = None
        if need > 0 and avail - need >= 12288:
            import numpy as np

            t0 = time.time()
            ballast = np.ones(need * MIB, dtype = np.uint8)
            obs["ballast_mib"] = need
            obs["ballast_s"] = round(time.time() - t0, 1)
            obs["meminfo_available_with_ballast"] = meminfo_available_mib()
            obs["forced"] = measure(B, mod, hwmod)
        elif need <= 0:
            obs["ballast_mib"] = 0
            obs["forced"] = obs["natural"]
            obs["forced_note"] = "cap already engaged without ballast"
        else:
            obs["forced_skip"] = "not enough host RAM to push MemAvailable below HIP free safely"
        del ballast
    except Exception:
        obs["backend_error"] = traceback.format_exc()[-2000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
