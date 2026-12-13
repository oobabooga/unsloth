#!/usr/bin/env python3
"""Probe: Studio's long INT8 attention check (`_long_check` in studio/backend/core/inference/diffusion_int8_attention.py)
on the real card, per state. Observes only (judged by criteria/i8long_check.py).

In a fresh child process (no in-memory verdicts; the long check keeps none on disk), for each dtype in bf16 / fp16 and
head dim 128 / 64 with the implementation the module picks for this card: the found dict of `_long_check`, its wall
time cold (first call, compiles the kernels) and warm (the in-memory caches cleared, 3 reruns, median). Independently of
the state's code, the EVEN_K (full last key tile) long binary is measured against fp32 attention the way head checks it
(`probe_aligned`), so the base arm has those numbers too. JSON to --out only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent = 2, default = str), encoding = "utf-8")


def _err(e: BaseException, n: int = 700) -> str:
    return f"{type(e).__name__}: {str(e)[:n]}"


def _clear(dia) -> None:
    for name in ("_LONG_CHECKS",):
        getattr(dia, name).clear()
    for name in ("_LONG_VERIFIED", "_VBLK_VERIFIED", "_LONG_BROKEN"):
        s = getattr(dia, name, None)
        if s is not None:
            s.clear()


def _aligned(dia, torch, dev, dtype, hd, config) -> dict:
    keys = dia._long_aligned_keys(config)
    with torch.no_grad():
        q, k, v = dia.probe_inputs(dev, dtype, keys, dia.LONG_PROBE_HEADS, hd, seed = keys)
        q = q[:, : dia.LONG_PROBE_QUERIES]
        out = dia.int8_attention(q, k, v, config = config)
        fin = bool(torch.isfinite(out).all())
        acc = dia.accuracy(out, dia.reference_attention(q, k, v)) if fin else None
        g = dia.SHARP_GAIN
        sharp = dia.int8_attention(q * g, k * g, v, config = config)
        sfin = bool(torch.isfinite(sharp).all())
        scos = dia.accuracy(sharp, dia.reference_attention(q * g, k * g, v))["cos"] if sfin else 0.0
    return {"keys": keys, "finite": fin, "sharp_finite": sfin, "cos": acc["cos"] if acc else 0.0,
            "rel_l1": acc["rel_l1"] if acc else float("inf"), "sharp_cos": scos}


def child(args) -> int:
    res: dict = {"state": args.state, "platform": sys.platform}
    try:
        sys.path.insert(0, str(Path(args.checkout) / "studio" / "backend"))
        import torch

        res.update(torch = torch.__version__, hip = getattr(torch.version, "hip", None),
                   cuda_available = torch.cuda.is_available())
        props = torch.cuda.get_device_properties(0)
        res["arch"] = (getattr(props, "gcnArchName", "") or "").split(":")[0]
        res["device"] = torch.cuda.get_device_name(0)
        try:
            import triton

            res["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            res["triton_error"] = _err(e, 200)
        from core.inference import diffusion_int8_attention as dia

        res["module_file"] = os.path.abspath(dia.__file__)
        res["module_from_checkout"] = res["module_file"].startswith(os.path.abspath(args.checkout))
        src = Path(dia.__file__).read_text(encoding = "utf-8")
        res["has_aligned_bars"] = "aligned_sharp_cos" in src
        res["bars"] = {"MIN_COSINE": dia.MIN_COSINE, "MAX_REL_L1": dia.MAX_REL_L1,
                       "MIN_SHARP_COSINE": dia.MIN_SHARP_COSINE}
        res["triton_available"] = bool(dia.triton_available())
        res["vblk_enabled"] = bool(dia.vblk_enabled())
        dev = "cuda:0"
        cells = {}
        for dname, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
            for hd in (128, 64):
                cell: dict = {}
                key = f"{dname}/hd{hd}"
                try:
                    impl = dia.implementation(0, hd)
                    cell["impl"] = impl
                    config = dia.device_config(0, hd, impl) if impl else None
                    cell["config"] = config
                    if impl is None:
                        cells[key] = cell
                        continue
                    _clear(dia)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    found = dia._long_check(dev, dtype, hd, impl)
                    torch.cuda.synchronize()
                    cell["cold_s"] = round(time.perf_counter() - t0, 4)
                    cell["found"] = dict(found) if found is not None else None
                    cell["verified"] = bool(found is not None and (0, hd, str(dtype), impl) in dia._LONG_VERIFIED)
                    if found is not None:
                        warm = []
                        for _ in range(3):
                            _clear(dia)
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            again = dia._long_check(dev, dtype, hd, impl)
                            torch.cuda.synchronize()
                            warm.append(time.perf_counter() - t0)
                            cell.setdefault("warm_ok", []).append(bool((again or {}).get("ok")))
                        cell["warm_s"] = [round(x, 4) for x in warm]
                        cell["warm_median_s"] = round(statistics.median(warm), 4)
                        if impl == "triton" and (config or {}).get("long_keys"):
                            try:
                                cell["probe_aligned"] = _aligned(dia, torch, dev, dtype, hd, config)
                            except Exception as e:  # noqa: BLE001
                                cell["probe_aligned"] = {"error": _err(e, 300)}
                except Exception as e:  # noqa: BLE001
                    cell["error"] = _err(e)
                    cell["traceback"] = traceback.format_exc()[-2000:]
                cells[key] = cell
        res["cells"] = cells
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
    env = dict(os.environ, PYTHONIOENCODING = "utf-8", UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL = "1")
    for k in ("UNSLOTH_DIFFUSION_INT8_ATTENTION_VBLK", "UNSLOTH_DIFFUSION_INT8_ATTENTION_IMPL"):
        env.pop(k, None)
    out = args.out.with_name(f"{args.out.stem}_child.json")
    t0 = time.time()
    try:
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", args.state, "--checkout",
                             args.checkout, "--out", str(out), "--child"], env = env, timeout = 2400).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    got = json.loads(out.read_text(encoding = "utf-8")) if out.is_file() else {"missing_output": True}
    got["rc"], got["seconds"] = rc, round(time.time() - t0, 1)
    _write(args.out, got)
    return 0


if __name__ == "__main__":
    sys.exit(main())
