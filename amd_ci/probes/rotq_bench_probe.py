#!/usr/bin/env python3
"""Probe: microbench of Studio's RDNA rotate + int8 quant kernel (rotq_rows) against candidate rewrites on gfx1151,
with a bit-identical check (int8 codes and fp32 row scales, byte compare) against the shipped kernel on the same card.
Observes only; judged by criteria/rotq_bench.py. Base tree only (the candidates ride in probes/rotq_cand.py).

  python rotq_bench_probe.py --state base --checkout states/base --out obs_base.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import statistics as st
import sys
import time
import traceback
from pathlib import Path

P1_K = (3072, 9216, 3840, 10240)
ALL_K = (768, 2048, 2560, 3072, 3840, 4096, 6144, 6912, 8192, 9216, 10240, 12288, 16384)
M_TIME = 4176


def _cfgs():
    out = []
    for bm, bk, w, hg in itertools.product((64, 128), (32, 64), (4, 8), (0, 1)):
        out.append(("v2", dict(bm = bm, bk = bk, warps = w, stages = 1, hgen = hg, pack = 1)))
    for w in (4, 8):
        out.append(("v2", dict(bm = 64, bk = 32, warps = w, stages = 1, hgen = 0, pack = 0)))
        out.append(("v2", dict(bm = 64, bk = 32, warps = w, stages = 2, hgen = 0, pack = 1)))
    for rows, w, hg in itertools.product((1, 2, 4, 8), (4, 8), (0, 1)):
        out.append(("dense", dict(rows = rows, bk = 32, warps = w, stages = 1, hgen = hg, pack = 1)))
    for rows in (1, 2, 4, 8):
        out.append(("dense", dict(rows = rows, bk = 64, warps = 8, stages = 1, hgen = 0, pack = 1)))
    for w in (4, 8):
        out.append(("base", dict(warps = w)))
    return out


def _name(kind, kw):
    return kind + ":" + ",".join(f"{k}={v}" for k, v in kw.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "errors": [], "p1": [], "p2": [], "aa": []}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if a.state != "base":
        obs.update({"skipped": "measured on the base tree only (candidates ride in the probe)", "verdict": "skipped"})
        save()
        return 0
    try:
        backend = Path(a.checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import torch
        import triton

        import rotq_cand as C
        from core.inference import diffusion_native_w8a8_rdna as R
        from core.inference.diffusion_convrot import build_convrot_hadamard

        dev = torch.device("cuda", 0)
        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                    "device": torch.cuda.get_device_name(0), "os": platform.platform(),
                    "studio_rotq_tile": list(R._CFG["rotq"]), "studio_rotq_warps": R._rotq_warps_for(dev),
                    "module": R.__file__})
        save()

        def launch(kind, kw, x, h):
            m, k = x.shape
            ng = k // 256
            q = torch.empty((m, k), device = x.device, dtype = torch.int8)
            s = torch.empty((m, 1), device = x.device, dtype = torch.float32)
            if kind == "studio":
                return R._rotq_launch(x, 256)
            if kind == "base":
                bm = 64
                while bm < ng:
                    bm *= 2
                rows = bm // ng
                C.rotq_base[(triton.cdiv(m, rows),)](x, h, q, s, m, ng, x.stride(0), G = 256, BLOCK_M = bm,
                                                     BLOCK_K = 32, ROWS = rows,
                                                     ROWS_P2 = max(triton.next_power_of_2(rows), 16), ROT = True,
                                                     num_warps = kw["warps"], num_stages = 1, enable_fp_fusion = False)
                return q, s
            if kind == "v2":
                bm = kw["bm"]
                while bm < ng:
                    bm *= 2
                rows = bm // ng
                C.rotq_v2[(triton.cdiv(m, rows),)](x, h, q, s, m, x.stride(0), NG = ng, G = 256, BLOCK_M = bm,
                                                   BLOCK_K = kw["bk"], ROWS = rows,
                                                   ROWS_P2 = max(triton.next_power_of_2(rows), 16), ROT = True,
                                                   HGEN = bool(kw["hgen"]), PACK = bool(kw["pack"]),
                                                   num_warps = kw["warps"], num_stages = kw["stages"],
                                                   enable_fp_fusion = False)
                return q, s
            rows = kw["rows"]
            na = 1 << (ng.bit_length() - 1)
            nb = ng - na
            la = max(rows * na, 16)
            lb = 0 if nb == 0 else max(triton.next_power_of_2(rows * nb), 16)
            if la + lb > 160:
                raise ValueError(f"lanes {la}+{lb} > 160")
            C.rotq_dense[(triton.cdiv(m, rows),)](x, h, q, s, m, x.stride(0), NG = ng, NA = na, G = 256,
                                                  BLOCK_K = kw["bk"], ROWS = rows, LA = la, LB = lb,
                                                  ROWS_P2 = max(triton.next_power_of_2(rows), 16),
                                                  HGEN = bool(kw["hgen"]), PACK = bool(kw["pack"]),
                                                  num_warps = kw["warps"], num_stages = kw["stages"],
                                                  enable_fp_fusion = False)
            return q, s

        gen = torch.Generator(device = "cpu").manual_seed(0)

        def make_x(m, k, dtype, seed):
            g = torch.Generator(device = "cpu").manual_seed(seed)
            x = torch.randn(m, k, generator = g) * 3
            x[:: max(1, m // 17)] *= 40  # heavy rows
            x[:, :: 97] *= 1e-4  # tiny lanes inside every group
            x = x.to(dtype)
            if m > 3:
                x[3] = 0
            return x.to(dev)

        def same(a, b):
            return bool(torch.equal(a[0], b[0])) and bool(torch.equal(a[1].view(torch.int32), b[1].view(torch.int32)))

        def ms_per_call(fn, n = 20, reps = 5):
            fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(reps):
                e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                e0.record()
                for _ in range(n):
                    fn()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) / n)
            return round(st.median(ts), 4), round(max(ts) - min(ts), 4)

        cfgs = _cfgs()
        hs = {dt: build_convrot_hadamard(256, device = dev, dtype = dt) for dt in (torch.bfloat16, torch.float16)}

        def bench_shape(k, m, cfg_list, rec_list, dtype = torch.bfloat16, time_it = True):
            h = hs[dtype]
            xs = [make_x(m, k, dtype, seed) for seed in (1, 2)]
            refs = [R._rotq_launch(x, 256) for x in xs]
            row = {"k": k, "m": m, "dtype": str(dtype).split(".")[-1], "cands": {}}
            if time_it:
                row["studio_ms_before"] = ms_per_call(lambda: R._rotq_launch(xs[0], 256))
            for kind, kw in cfg_list:
                nm = _name(kind, kw)
                rec = {}
                try:
                    t0 = time.time()
                    got = [launch(kind, kw, x, h) for x in xs]
                    torch.cuda.synchronize()
                    rec["first_s"] = round(time.time() - t0, 2)
                    rec["bit_identical"] = all(same(g, r) for g, r in zip(got, refs))
                    if not rec["bit_identical"]:
                        g0, r0 = got[0], refs[0]
                        rec["code_diffs"] = int((g0[0] != r0[0]).sum())
                        rec["scale_diffs"] = int((g0[1].view(torch.int32) != r0[1].view(torch.int32)).sum())
                    if time_it:
                        rec["ms"], rec["spread"] = ms_per_call(lambda: launch(kind, kw, xs[0], h))
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                row["cands"][nm] = rec
            if time_it:
                row["studio_ms_after"] = ms_per_call(lambda: R._rotq_launch(xs[0], 256))
            rec_list.append(row)
            del xs, refs
            torch.cuda.empty_cache()
            save()

        # A/A: the shipped kernel against itself, 3 rounds at the two klein shapes
        for _ in range(3):
            for k in (3072, 9216):
                x = make_x(M_TIME, k, torch.bfloat16, 1)
                obs["aa"].append({"k": k, "ms": ms_per_call(lambda: R._rotq_launch(x, 256))})
        save()
        t_p1 = time.time()
        for k in P1_K:
            bench_shape(k, M_TIME, cfgs, obs["p1"])
        obs["p1_s"] = round(time.time() - t_p1, 1)
        # phase 2: the best bit-identical configs per family by summed phase-1 time, on every shape
        tot: dict = {}
        for row in obs["p1"]:
            for nm, rec in row["cands"].items():
                if rec.get("bit_identical") and "ms" in rec:
                    tot.setdefault(nm, []).append(rec["ms"])
        ok = {nm: sum(v) for nm, v in tot.items() if len(v) == len(P1_K)}
        pick = []
        for fam in ("v2", "dense"):
            fam_sorted = sorted((v, nm) for nm, v in ok.items() if nm.startswith(fam + ":"))
            pick += [nm for _, nm in fam_sorted[:3]]
        obs["p2_pick"] = pick
        by_name = {_name(kd, kw): (kd, kw) for kd, kw in cfgs}
        p2 = [by_name[nm] for nm in pick]
        for k in ALL_K:
            bench_shape(k, M_TIME, p2, obs["p2"])
        for k in (3072, 9216, 3840, 6912):
            bench_shape(k, 4096, p2, obs["p2"])
            for m in (1, 17, 1040, 4101):
                bench_shape(k, m, p2, obs["p2"], time_it = False)
            bench_shape(k, 4101, p2, obs["p2"], dtype = torch.float16, time_it = False)
        obs["verdict"] = "ok"
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"{type(e).__name__}: {e}\n{traceback.format_exc()[-3000:]}")
        obs["verdict"] = "error"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
