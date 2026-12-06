"""Tune the MoE grouped GEMM kernels for several common shapes (bf16) through the checkout's own
autotune_cache._run_moe_autotuning_on, recording every benched config. Prints 'G753SWEEP {json}'."""
import json
import os
import sys
import time

import torch

import g753_bench_hook as hook

hook.install()
import unsloth.kernels.moe.autotune_cache as ac  # noqa: E402

SHAPES = [  # name, E, hidden, intermediate, top_k (the two GEMMs of one MoE layer)
    ("qwen3_30b_a3b.gate_up", 128, 2048, 768, 8),
    ("qwen3_30b_a3b.down", 128, 768, 1024, 8),
    ("qwen3_next.gate_up", 512, 2048, 512, 10),
    ("qwen3_next.down", 512, 512, 1024, 10),
    ("glm47_flash.gate_up", 64, 2048, 1536, 4),
    ("glm47_flash.down", 64, 1536, 1024, 4),
    ("gpt_oss_20b_bf16.gate_up", 32, 2880, 2880, 4),
    ("gpt_oss_20b_bf16.down", 32, 2880, 1440, 4),
]
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 3600
only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else None
res = {"shapes": [], "arch": torch.cuda.get_device_properties(0).gcnArchName if torch.version.hip else
       torch.cuda.get_device_name(), "triton": __import__("triton").__version__, "torch": torch.__version__,
       "autotuning_file": __import__("unsloth.kernels.moe.grouped_gemm.kernels.autotuning",
                                     fromlist=["x"]).__file__}
t_all = time.time()
for name, E, H, I, k in SHAPES:
    if only and name.split(".")[0] not in only:
        continue
    if time.time() - t_all > budget:
        res["shapes"].append({"name": name, "skipped": "budget"})
        continue
    hook.TAG[0] = name
    n0, b0, j0, jc0 = len(hook.RECORDS), hook.ST["bench"], hook.ST["jit"], hook.CN["jit"]
    t = time.time()
    rec = {"name": name, "E": E, "H": H, "I": I, "top_k": k}
    try:
        cfgs = ac._run_moe_autotuning_on("cuda", E, H, I, k, torch.bfloat16)
        torch.cuda.synchronize()
        rec["chosen"] = [{kk: getattr(c, kk) for kk in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K",
                                                         "num_warps", "num_stages")} for c in cfgs]
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[:600]
    rec["wall_s"] = round(time.time() - t, 2)
    rec["bench_s"] = round(hook.ST["bench"] - b0, 2)
    rec["jit_s"] = round(hook.ST["jit"] - j0, 2)
    rec["jit_n"] = hook.CN["jit"] - jc0
    rec["benches"] = hook.RECORDS[n0:]
    res["shapes"].append(rec)
    print("SHAPE", name, rec["wall_s"], len(rec["benches"]), rec.get("error", ""), flush=True)
    torch.cuda.empty_cache()
res["total_s"] = round(time.time() - t_all, 1)
print("G753SWEEP " + json.dumps(res), flush=True)
