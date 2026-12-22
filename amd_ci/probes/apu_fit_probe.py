"""Observe the real HIP / WDDM readings and the paged-load --fit-target this checkout emits."""
import argparse, json, os, sys, time, traceback
from pathlib import Path

MIB = 1024 * 1024
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.checkout / "studio" / "backend"))
obs = {"state": a.state, "platform": sys.platform}


def rec(name, fn):
    t = time.perf_counter()
    try:
        v = fn()
    except Exception as e:
        v = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-800:]}
    obs[name] = v
    obs.setdefault("seconds", {})[name] = round(time.perf_counter() - t, 2)
    return v


import torch
import core.inference.llama_cpp as M
import utils.hardware.hardware as hw

B = M.LlamaCppBackend
obs["llama_cpp_file"] = M.__file__
rec("hip_mib", lambda: [int(v) // MIB for v in torch.cuda.mem_get_info(0)])
rec("device", lambda: {"name": torch.cuda.get_device_name(0), "n": torch.cuda.device_count(), "hip": torch.version.hip})
rec("unified_ids", lambda: sorted(B._rocm_unified_memory_gpu_ids()))
rec("total_ram_mib", lambda: B._total_system_memory_mib())
rec("avail_mib", lambda: B._available_system_memory_mib())
rec("commit_mib", lambda: M._windows_host_commit_headroom_mib())
rec("registry", lambda: [{k: r.get(k) for k in ("name", "dedicated_memory_bytes", "shared_memory_bytes")}
                         for r in (hw._windows_amd_adapter_records_by_luid(distinguish_failure=True) or {}).values()])
rec("wddm_used_mib", lambda: None if (u := B._windows_apu_gpu_used_bytes()) is None else int(u) // MIB)
rec("carve_free_mib", lambda: B._windows_apu_carve_out_free_mib())
rec("shared_cap_free_mib", lambda: B._windows_hip_apu_shared_cap_free_mib())
rows = rec("rows", lambda: [list(r) for r in B._get_gpu_memory(None)])


def emit(argv=(), env=None, user=(), n=1, vulkan=False):
    r = [(i, 50000) for i in range(n)]
    args = ["--fit", "on", *argv, *user]
    if hasattr(B, "_paged_fit_headroom_with_lift"):
        flags, mib = B._paged_fit_headroom_with_lift(args, env or {}, list(user), r, 15360, is_vulkan_backend=vulkan)
    else:
        flags = B._paged_fit_headroom_flags(args, env or {}, list(user), gpu_count=n, headroom_mib=15360)
        mib = 15360
    return {"flags": flags, "headroom_mib": mib}


rec("emit_plain", emit)
rec("emit_user", lambda: emit(user=["--fit-target", "4096"]))
rec("emit_fit_off", lambda: emit(argv=["--fit", "off"]))
rec("emit_two", lambda: emit(n=2))
rec("emit_vulkan", lambda: emit(vulkan=True))
rec("emit_rpc", lambda: emit(argv=["--rpc", "10.0.0.1:50052"]))
if hasattr(B, "_rocm_apu_unbacked_free_mib"):
    rec("unbacked", lambda: list(B._rocm_apu_unbacked_free_mib([0])))
os.environ["UNSLOTH_ENABLE_UNIFIED_MEMORY"] = "1"
rec("emit_managed", emit)
rec("hip_after_mib", lambda: [int(v) // MIB for v in torch.cuda.mem_get_info(0)])
a.out.write_text(json.dumps(obs, indent=2, default=str), encoding="utf-8")
