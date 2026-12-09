#!/usr/bin/env python3
"""Run og1_cell.py with Core's unified-memory block swap guard bypassed (diagnostic only).

gfx1151 (Radeon 8060S) is an integrated unified-memory GPU, so unsloth refuses offload_layers there
(`_check_block_swap` -> `is_integrated_unified_memory_gpu()`). To exercise the ROCm block swap code paths (HIP
streams, pinned host memory, async copies, O_DIRECT disk reads) this wrapper imports unsloth, records what the real
check returned, then rebinds every module-level `is_integrated_unified_memory_gpu` in unsloth* modules to return
False, and runs og1_cell.py unchanged. Usage: og1_bypass_cell.py --bypass-out B.json -- <og1_cell.py args>
"""

import json
import os
import runpy
import sys

argv = sys.argv[1:]
bypass_out = None
if argv[:1] == ["--bypass-out"]:
    bypass_out, argv = argv[1], argv[2:]
if argv[:1] == ["--"]:
    argv = argv[1:]

U, Z = os.environ.get("OG1_UNSLOTH"), os.environ.get("OG1_ZOO")
if U and Z:
    sys.path[:0] = [U, Z]
rec = {"patched": [], "real_value": None}
try:
    import unsloth  # noqa: F401
    import unsloth.models._uma_safetensors as _uma

    import torch

    try:
        rec["device_is_integrated"] = [int(getattr(torch.cuda.get_device_properties(i), "is_integrated", -1))
                                       for i in range(torch.cuda.device_count())]
    except Exception as e:  # noqa: BLE001
        rec["device_is_integrated"] = "error: " + repr(e)
    rec["UNSLOTH_FORCE_UMA"] = os.environ.get("UNSLOTH_FORCE_UMA")
    rec["guard_value_after_env"] = bool(_uma.is_integrated_unified_memory_gpu())

    def _false(*a, **k):
        return False

    for name, mod in list(sys.modules.items()):
        if name.startswith("unsloth") and mod is not None and callable(getattr(mod, "is_integrated_unified_memory_gpu", None)):
            setattr(mod, "is_integrated_unified_memory_gpu", _false)
            rec["patched"].append(name)
except Exception as e:  # noqa: BLE001
    rec["error"] = repr(e)
if bypass_out:
    with open(bypass_out, "w", encoding = "utf-8") as f:
        json.dump(rec, f)
cell = os.path.join(os.path.dirname(os.path.abspath(__file__)), "og1_cell.py")
sys.argv = [cell] + argv
runpy.run_path(cell, run_name = "__main__")
