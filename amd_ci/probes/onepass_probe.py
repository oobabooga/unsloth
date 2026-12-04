#!/usr/bin/env python3
"""Probe: the one-pass int8 widen (diffusion_fp8_dequant.int8_one_pass) on this GPU, Triton hidden: bitwise vs the old
chunked widen and the whole-layer formula, for every int8 code at FLUX.3 Klein weight shapes, and its time.
Head state only (base has no one-pass function: recorded as such).
  python onepass_probe.py --state head --checkout <tree> --out obs.json"""
from __future__ import annotations
import argparse, json, sys, traceback
from pathlib import Path
sys.modules["triton"] = None  # type: ignore[assignment]  # as a venv without triton-windows

SHAPES = [(3072, 3072), (9216, 3072), (18432, 3072), (3072, 9216), (27648, 3072)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "rows": []}
    sys.path.insert(0, str(Path(a.checkout).resolve() / "studio" / "backend"))
    try:
        import torch
        import core.inference.diffusion_fp8_dequant as fd
        obs.update(torch = torch.__version__, hip = torch.version.hip, platform = sys.platform,
                   arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None))
        has = hasattr(fd, "int8_one_pass")
        obs["has_one_pass"] = has
        dev = torch.device("cuda", 0)
        gen = torch.Generator(device = "cpu").manual_seed(0)

        def timeit(fn, n = 20):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(n):
                e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                e0.record(); fn(); e1.record(); e1.synchronize(); ts.append(e0.elapsed_time(e1))
            return round(sorted(ts)[len(ts) // 2], 4)

        # every int8 code x a spread of scales (extremes, subnormal, negative)
        scales = torch.tensor([1.0, 2.0**-20, 2.0**20, 1 / 127, 0.7, 3.3e-3, 1e-40, 2.0**-140, -1.5, 2.0**100, 7.1e-5])
        codes = torch.arange(-128, 128, dtype = torch.int16).to(torch.int8).repeat(len(scales), 1).to(dev)
        sc = scales.to(dev)
        allc = {}
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            want = (codes.to(torch.float32) * sc[:, None]).to(dt)
            got = fd.int8_one_pass(codes, sc, dt) if has else None
            allc[str(dt)] = None if got is None else bool(torch.equal(got, want))
        obs["all_codes_bitwise"] = allc
        for n, k in SHAPES:
            q = torch.randint(-127, 128, (n, k), generator = gen, dtype = torch.int8).to(dev)
            s = (torch.rand(n, generator = gen) * 1e-3 + 1e-5).to(dev)
            row = {"n": n, "k": k}
            ref = (q.to(torch.float32) * s[:, None]).to(torch.bfloat16)
            chunked = fd.dequant_rows(q, s, torch.bfloat16, lambda c: c.to(torch.float32), triton_ok = False) \
                if not has else None
            # the old chunked widen: the gate forced shut
            if has:
                import os
                os.environ[fd.INT8_ONE_PASS_ENV] = "0"
                chunked = fd.dequant_rows(q, s, torch.bfloat16, lambda c: c.to(torch.float32))
                row["ms_old"] = timeit(lambda: fd.dequant_rows(q, s, torch.bfloat16, lambda c: c.to(torch.float32)))
                os.environ.pop(fd.INT8_ONE_PASS_ENV)
                row["gate_open"] = fd.int8_one_pass_ok(q, torch.bfloat16, None)
                new = fd.dequant_rows(q, s, torch.bfloat16, lambda c: c.to(torch.float32))
                row["new_eq_old"] = bool(torch.equal(new, chunked))
                row["new_eq_formula"] = bool(torch.equal(new, ref))
                row["ms_new"] = timeit(lambda: fd.dequant_rows(q, s, torch.bfloat16, lambda c: c.to(torch.float32)))
            else:
                row["old_eq_formula"] = bool(torch.equal(chunked, ref))
                row["ms_old"] = timeit(lambda: fd.dequant_rows(q, s, torch.bfloat16, lambda c: c.to(torch.float32)))
            obs["rows"].append(row)
            print(row, flush = True)
            del q, ref, chunked
            torch.cuda.empty_cache()
        obs["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(exc)[:800]
        obs["traceback"] = traceback.format_exc()[-3000:]
    out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
