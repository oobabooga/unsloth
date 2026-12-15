#!/usr/bin/env python3
"""Probe: MiniMax-H3 video attention at the serving shape, native SDPA vs Studio's long Triton INT8 kernel, on this
card. Observes only (judged by criteria/h3w_race_micro.py).

Per state, ROUNDS fresh child processes. Each child, with the checkout's Studio code and the Studio venv's torch:
  setup    Studio's Windows wide-head SDPA guard installed as the worker does; versions, arch, free host memory
  check    _i8.verdict(dev, bf16, 56, 128, timed=False, impl_only="triton") (the race's load-time check), wall time
  race     _i8._median_ms({native, int8}) at 15431 rows, 3 times (exactly the race Studio runs)
  bench    own CUDA-event timing: 3 warmups each, then 12 interleaved ABBA rounds, every sample kept
  ops      profiler op names of one native call (which SDPA kernel served it)
  output   int8 finite and bit-identical twice; int8 vs native accuracy
JSON to --out only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROWS = 15431
ROUNDS = 2


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent = 2, default = str), encoding = "utf-8")


def _err(e: BaseException, n: int = 900) -> str:
    return f"{type(e).__name__}: {str(e)[:n]}"


def _host_mem() -> dict:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {"available_gb": round(vm.available / 1e9, 1), "free_gb": round(getattr(vm, "free", 0) / 1e9, 1),
                "total_gb": round(vm.total / 1e9, 1)}
    except Exception as e:  # noqa: BLE001
        return {"error": _err(e, 200)}


def child(args) -> int:
    res: dict = {"state": args.state}
    try:
        backend_dir = str(Path(args.checkout) / "studio" / "backend")
        sys.path.insert(0, backend_dir)
        import torch

        res.update(torch = torch.__version__, hip = getattr(torch.version, "hip", None), platform = sys.platform,
                   python = sys.version.split()[0], host_mem_start = _host_mem())
        try:
            import triton

            res["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            res["triton"] = _err(e, 200)
        p = torch.cuda.get_device_properties(0)
        res["arch"] = getattr(p, "gcnArchName", "").split(":")[0]
        res["device"] = p.name
        try:
            import core._rocm_windows_sdpa as G

            res["sdpa_guard"] = bool(G.install_windows_rocm_wide_head_sdpa_guard())
        except Exception as e:  # noqa: BLE001
            res["sdpa_guard"] = _err(e, 300)
        import core.inference.diffusion_int8_attention as I8
        import core.inference.video_minimax_h3_attn as A

        res["i8_file"] = I8.__file__
        res["from_checkout"] = os.path.normcase(os.path.abspath(I8.__file__)).startswith(
            os.path.normcase(os.path.abspath(args.checkout)))
        dev = torch.device("cuda:0")
        dt = torch.bfloat16
        with torch.no_grad(), torch.cuda.device(dev):
            t0 = time.time()
            check = I8.verdict(dev, dt, 56, 128, timed = False, impl_only = "triton")
            res["check_s"] = round(time.time() - t0, 2)
            res["check"] = {"ok": check.get("ok"), "impl": check.get("impl"), "error": check.get("error"),
                            "long_ok": (check.get("long") or {}).get("ok"),
                            "vblk_equal": (check.get("long") or {}).get("vblk_equal")}
            res["vblk_enabled"] = I8.vblk_enabled()
            q, k, v = I8.probe_inputs(dev, dt, ROWS, 56, 128)
            arms = {"native": lambda: A._video_dispatch(q, k, v, None), "int8": lambda: I8.int8_attention(q, k, v)}
            t0 = time.time()
            first = arms["int8"]()
            torch.cuda.synchronize()
            res["int8_first_call_s"] = round(time.time() - t0, 2)
            res["race_ms"] = [I8._median_ms(arms) for _ in range(3)]
            for fn in arms.values():
                for _ in range(3):
                    fn()
            torch.cuda.synchronize()
            samples: dict = {n: [] for n in arms}
            for r in range(12):
                order = ("native", "int8") if r % 2 == 0 else ("int8", "native")
                for name in order:
                    a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                    a.record()
                    arms[name]()
                    b.record()
                    b.synchronize()
                    samples[name].append(round(a.elapsed_time(b), 2))
            res["bench_ms"] = samples
            from torch.profiler import ProfilerActivity, profile

            with profile(activities = [ProfilerActivity.CPU]) as prof:
                arms["native"]()
                torch.cuda.synchronize()
            res["native_ops"] = sorted({ev.name for ev in prof.events()
                                        if "attention" in ev.name or "sdpa" in ev.name.lower()})
            second = arms["int8"]()
            third = arms["int8"]()
            ref = arms["native"]()
            res["int8_finite"] = bool(torch.isfinite(first).all()) and bool(torch.isfinite(second).all())
            res["int8_repeat_equal"] = bool(torch.equal(first, second)) and bool(torch.equal(second, third))
            res["native_finite"] = bool(torch.isfinite(ref).all())
            res["int8_vs_native"] = I8.accuracy(second, ref)
            res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        res["host_mem_end"] = _host_mem()
    except Exception as e:  # noqa: BLE001
        res["error"] = _err(e)
        res["traceback"] = traceback.format_exc()[-3000:]
    _write(args.out, res)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--child", action = "store_true", help = argparse.SUPPRESS)
    args = ap.parse_args()
    args.checkout = str(Path(args.checkout).resolve())
    if args.child:
        return child(args)
    runs = []
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    for i in range(ROUNDS):
        out = args.out.with_name(f"{args.out.stem}_child{i}.json")
        t0 = time.time()
        try:
            rc = subprocess.run([sys.executable, __file__, "--state", args.state, "--checkout", args.checkout,
                                 "--out", str(out), "--child"], env = env, timeout = 2400).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        got = json.loads(out.read_text(encoding = "utf-8")) if out.is_file() else {"missing_output": True}
        got["rc"], got["seconds"] = rc, round(time.time() - t0, 1)
        runs.append(got)
    _write(args.out, {"state": args.state, "runs": runs})
    return 0


if __name__ == "__main__":
    sys.exit(main())
