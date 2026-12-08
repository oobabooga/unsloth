#!/usr/bin/env python3
"""Run is3_cell.py variants sequentially (one subprocess each), summary JSON to --out."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = {
    # name: (mode, extra args, env)
    "stress_default": ("stress", [], {}),
    "stress_hiplike": ("stress", [], {"UNSLOTH_FUSED_LINEAR_FLASH": "0", "UNSLOTH_LOGPROB_FP32_LOGITS": "0"}),
    "stress_fl0": ("stress", [], {"UNSLOTH_FUSED_LINEAR": "0"}),
    "d05_default": ("train", ["--drop", "0.05"], {}),
    "d0_default": ("train", ["--drop", "0"], {}),
    "d05_return_logits": ("train", ["--drop", "0.05"], {"UNSLOTH_RETURN_LOGITS": "1"}),
    "d05_fused_linear0": ("train", ["--drop", "0.05"], {"UNSLOTH_FUSED_LINEAR": "0"}),
    "d05_nonblocking0": ("train", ["--drop", "0.05"], {"UNSLOTH_NON_BLOCKING_BATCHES": "0"}),
    "d05_chunked_ce0": ("train", ["--drop", "0.05"], {"UNSLOTH_CHUNKED_CE": "0"}),
    "d05_fl_triton0": ("train", ["--drop", "0.05"], {"UNSLOTH_FUSED_LINEAR_TRITON": "0"}),
    "d05_launch_blocking": ("train", ["--drop", "0.05"], {"HIP_LAUNCH_BLOCKING": "1", "CUDA_LAUNCH_BLOCKING": "1"}),
    "d05_hiplike": ("train", ["--drop", "0.05"], {"UNSLOTH_FUSED_LINEAR_FLASH": "0", "UNSLOTH_LOGPROB_FP32_LOGITS": "0"}),
    "d05_gc_true": ("train", ["--drop", "0.05", "--gc", "true"], {}),
    "d0_return_logits": ("train", ["--drop", "0"], {"UNSLOTH_RETURN_LOGITS": "1"}),
    "d05_keep_on_device": ("train", ["--drop", "0.05"], {"UNSLOTH_GC_KEEP_ON_DEVICE": "1"}),
    "d05_sdma0": ("train", ["--drop", "0.05"], {"HSA_ENABLE_SDMA": "0"}),
    "d05_no_double_buffer": ("train", ["--drop", "0.05"], {"UNSLOTH_DISABLE_DOUBLE_BUFFER": "1"}),
    "d05_no_pinned": ("train", ["--drop", "0.05"], {"UNSLOTH_DISABLE_PINNED_MEMORY": "1"}),
    "d0_gc_false": ("train", ["--drop", "0", "--gc", "false"], {}),
    "d05_side_sleep": ("train", ["--drop", "0.05"], {"IS3_SIDE_SLEEP": "20000000"}),
    "d05_side_sleep_offload": ("train", ["--drop", "0.05"], {"IS3_SIDE_SLEEP": "20000000", "UNSLOTH_GC_KEEP_ON_DEVICE": "0"}),
    "d05_side_sleep_rl": ("train", ["--drop", "0.05"], {"IS3_SIDE_SLEEP": "20000000", "UNSLOTH_RETURN_LOGITS": "1"}),
    "d0_dbg": ("train", ["--drop", "0"], {"IS3_DEBUG_AGENT": "1"}),
    "d0_plain": ("train", ["--drop", "0", "--plain", "1"], {}),
    "d05_plain": ("train", ["--drop", "0.05", "--plain", "1"], {}),
    "d0_plain_nogc": ("train", ["--drop", "0", "--plain", "1", "--gc", "false"], {}),
    "d0_compile_off": ("train", ["--drop", "0"], {"UNSLOTH_COMPILE_DISABLE": "1"}),
    "d0_serialize": ("train", ["--drop", "0"], {"AMD_SERIALIZE_KERNEL": "3"}),
    "d0_fused_linear0": ("train", ["--drop", "0"], {"UNSLOTH_FUSED_LINEAR": "0"}),
    "d0_sdma0": ("train", ["--drop", "0"], {"HSA_ENABLE_SDMA": "0"}),
    "d0_nopf": ("train", ["--drop", "0"], {"UNSLOTH_DISABLE_AUTO_PADDING_FREE": "1"}),
    "d05_nopf": ("train", ["--drop", "0.05"], {"UNSLOTH_DISABLE_AUTO_PADDING_FREE": "1"}),
    "d0_sdp_math": ("train", ["--drop", "0"], {"IS3_SDP": "math"}),
    "d0_sdp_eff": ("train", ["--drop", "0"], {"IS3_SDP": "efficient"}),
    "sdpa_flash": ("sdpa", [], {"IS3_SDP": "flash"}),
    "sdpa_eff": ("sdpa", [], {"IS3_SDP": "efficient"}),
    "sdpa_flash_ser": ("sdpa", [], {"IS3_SDP": "flash", "AMD_SERIALIZE_KERNEL": "3"}),
    "d05_gc_false": ("train", ["--drop", "0.05", "--gc", "false"], {}),
}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--variants", default = ",".join(VARIANTS))
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 1500)
ap.add_argument("--steps", type = int, default = 30)
ap.add_argument("--iters", type = int, default = 200)
ap.add_argument("--extra-env", default = "")
ap.add_argument("--cell", default = str(HERE / "is3_cell.py"))
a = ap.parse_args()

out = Path(a.out)
work = out.parent / (out.stem + "_cells")
work.mkdir(parents = True, exist_ok = True)
summary = {"variants": {}}
extra = dict(kv.split("=", 1) for kv in a.extra_env.split(",") if "=" in kv)
for name in [v for v in a.variants.split(",") if v]:
    mode, args, env = VARIANTS[name]
    cell_out = work / f"{name}.json"
    log = work / f"{name}.log"
    e = dict(os.environ, PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", **extra, **env)
    cmd = [a.python, a.cell, "--mode", mode, "--out", str(cell_out),
           "--steps", str(a.steps), "--iters", str(a.iters)] + args
    t0 = time.time()
    with open(log, "w") as f:
        try:
            p = subprocess.run(cmd, env = e, stdout = f, stderr = subprocess.STDOUT, timeout = a.timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec = {"rc": rc, "seconds": round(time.time() - t0, 1), "env": env, "args": args}
    try:
        r = json.loads(cell_out.read_text())
        for k in ("side_sleep", "finished", "n_bad_steps", "n_bad", "worst_grad_rel_err", "error", "versions", "data",
                  "fused_linear_calls", "train_s"):
            if k in r:
                rec[k] = r[k]
        if "steps" in r:
            rec["steps_done"] = len(r["steps"])
            rec["bad_steps"] = [(s["step"], s["bad_micro"], s.get("grad_norm")) for s in r["steps"]
                                if s["bad_micro"] or not (s.get("grad_norm") is None or s["grad_norm"] < 1e4)]
            rec["grad_norms"] = [s.get("grad_norm") for s in r["steps"]]
        if "iters" in r:
            rec["bad_iters"] = [x for x in r["iters"] if not x.get("finite", True) or x.get("grad_rel_err", 0) > 0.05
                                or max(x.get(k, 0) for k in ("out", "dq", "dk", "dv")) > 0.1][:20]
    except Exception as ex:  # noqa: BLE001
        rec["parse_error"] = repr(ex)
    try:
        rec["log_tail"] = log.read_text(errors = "replace")[-3000:]
    except Exception:  # noqa: BLE001
        pass
    summary["variants"][name] = rec
    out.write_text(json.dumps(summary, indent = 1, default = str))
    print(name, {k: rec.get(k) for k in ("rc", "seconds", "finished", "n_bad_steps", "n_bad", "steps_done")}, flush = True)
