#!/usr/bin/env python3
"""Probe: what free memory does this checkout's torch arm plan with on a Windows HIP APU, and does
the adapter keep that much resident? Observes only."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

MIB = 1024 ** 2

FILL = r"""
import json, sys, time, torch
target = int(sys.argv[1]); chunk = 512
held, out = [], {"target_mib": target}
try:
    while len(held) * chunk < target:
        t = torch.empty(chunk * 1024 * 1024, dtype = torch.uint8, device = "cuda")
        t.zero_()
        held.append(t)
    torch.cuda.synchronize()
    out["allocated_mib"] = len(held) * chunk
    host = torch.ones(24 * 1024, dtype = torch.uint8)
    dev = host.to("cuda", non_blocking = False)
    torch.cuda.synchronize()
    out["copy_ok"] = bool(int(dev.sum().item()) == 24 * 1024)
    for t in held[:: max(1, len(held) // 8)]:
        t.add_(1)
    torch.cuda.synchronize()
    out["ok"] = True
except Exception as e:
    out["ok"] = False
    out["allocated_mib"] = len(held) * chunk
    out["error"] = f"{type(e).__name__}: {e}"[:400]
print("FILLJSON " + json.dumps(out), flush = True)
"""


def registry():
    import winreg
    key = r"SOFTWARE\Microsoft\DirectX"
    rows = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as dx:
        for i in range(winreg.QueryInfoKey(dx)[0]):
            sub = winreg.EnumKey(dx, i)
            if not sub.startswith("{"):
                continue
            with winreg.OpenKey(dx, sub) as k:
                try:
                    if int(winreg.QueryValueEx(k, "VendorId")[0]) != 0x1002:
                        continue
                except OSError:
                    continue
                row = {"description": str(winreg.QueryValueEx(k, "Description")[0])}
                for name in ("DedicatedVideoMemory", "DedicatedSystemMemory", "SharedSystemMemory"):
                    try:
                        row[name] = int(winreg.QueryValueEx(k, name)[0])
                    except OSError:
                        row[name] = None
                rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform}
    try:
        obs["registry"] = registry()
    except Exception as e:  # noqa: BLE001
        obs["registry_error"] = f"{type(e).__name__}: {e}"
    backend = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend))
    try:
        from core.inference import llama_cpp as lc  # noqa: PLC0415
        B = lc.LlamaCppBackend
        obs["module_file"] = lc.__file__
        binary = B._find_llama_server_binary()
        obs["binary"] = binary
        try:
            obs["is_vulkan"] = bool(B._is_vulkan_backend(binary))
            obs["backends"] = sorted(B._installed_ggml_backends(binary) or [])
        except Exception as e:  # noqa: BLE001
            obs["backend_error"] = f"{type(e).__name__}: {e}"
        obs["unified_ids"] = sorted(B._rocm_unified_memory_gpu_ids() or [])
        used = B._windows_apu_gpu_used_bytes()
        obs["adapter_used_mib"] = None if used is None else int(used) // MIB
        obs["avail_ram_mib"] = B._available_system_memory_mib()
        rows = B._get_gpu_memory_torch(binary, True)
        obs["torch_rows"] = [list(r) for r in rows]
        obs["planned_free_mib"] = int(rows[0][1]) if rows else None
        cap_fn = getattr(lc, "_windows_hip_apu_auto_ctx_cap", None)
        obs["has_auto_ctx_cap"] = cap_fn is not None
        obs["auto_ctx_cap"] = cap_fn(binary) if cap_fn else None
        shared_fn = getattr(B, "_windows_hip_apu_shared_cap_free_mib", None)
        obs["shared_cap_free_mib"] = shared_fn() if shared_fn else None
    except Exception as e:  # noqa: BLE001
        import traceback
        obs["studio_error"] = traceback.format_exc()[-2000:]
    target = obs.get("planned_free_mib")
    if target:
        target = max(512, int(target) - 1024)
        try:
            p = subprocess.run([sys.executable, "-c", FILL, str(target)], capture_output = True,
                               text = True, timeout = 900, encoding = "utf-8", errors = "replace")
            line = next((l for l in p.stdout.splitlines() if l.startswith("FILLJSON ")), None)
            obs["fill"] = json.loads(line[9:]) if line else {"ok": False, "error": "no result",
                                                              "rc": p.returncode,
                                                              "stderr": p.stderr[-1500:]}
            obs["fill"]["rc"] = p.returncode
        except subprocess.TimeoutExpired:
            obs["fill"] = {"ok": False, "error": "timeout", "target_mib": target}
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
