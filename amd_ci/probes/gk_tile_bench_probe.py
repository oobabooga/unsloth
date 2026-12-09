#!/usr/bin/env python3
"""Probe: RDNA W8A8 int8 GEMM tile sweep at FLUX.3 klein (distilled) 1024^2 shapes on gfx1151 (observes only; judged by
criteria/gk_tile_bench.py). Measured on the BASE tree only (origin/main); the head state is skipped.

The tile race is switched off (UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE=0) so "today" is the static tile Studio launches for
the shape bucket; the race candidates are timed as explicit arms. Per shape:
  1. compile every swept tile (GROUP_M 8), check torch.equal of its bf16 output against today's, and today's against an
     fp64 oracle (int64-exact accumulation, the same fp32 epilogue order) on the first 512 rows
  2. screen every tile (median of 3), then an interleaved final race (rounds x reps, CUDA events, median) of today,
     the race tiles, the 8 fastest screened tiles and GROUP_M 1/2/4/16 variants of the best 3
  3. bf16 F.linear at the same shape (hipBLASLt, with Studio's TunableOp table when the tree ships one) for context

  python gk_tile_bench_probe.py --state base --checkout states/base --out obs_base.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import traceback
from pathlib import Path

# (rows, N, K, calls per step): 1024^2, 4096 image rows (5 image mode blocks), 4176 joint rows (28 single blocks);
# per block Q / K / V / out (N 3072, K 3072), MLP in (N 18432, K 3072), MLP out (N 3072, K 9216).
SHAPES = [
    (4176, 3072, 3072, 112),
    (4176, 18432, 3072, 28),
    (4176, 3072, 9216, 28),
    (4096, 3072, 3072, 20),
    (4096, 18432, 3072, 5),
    (4096, 3072, 9216, 5),
]


def sweep_tiles():
    out = []
    for bm in (64, 128, 256):
        for bn in (64, 128, 256):
            for bk in (32, 64, 128, 256):
                for w in (4, 8):
                    for s in (1, 2):
                        per_thread = bm * bn / (32 * w)
                        if per_thread < 32 or per_thread > 256:
                            continue
                        if (bm + bn) * bk * s > 98304:
                            continue
                        out.append((bm, bn, bk, 8, w, s))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--rounds", type = int, default = 5)
    ap.add_argument("--reps", type = int, default = 5)
    ap.add_argument("--budget-s", type = float, default = 2100)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "rows": [], "errors": []}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if a.state != "base":
        obs["skipped"] = "measured on the base tree (origin/main) only"
        obs["verdict"] = "skipped"
        save()
        return 0
    t_start = time.time()
    os.environ["UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"] = "0"
    backend = Path(a.checkout).resolve() / "studio" / "backend"
    tables = sorted((backend / "core" / "inference" / "rocm_gemm_tables").glob("*.csv"))
    if tables:
        os.environ.update({"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "0",
                           "PYTORCH_TUNABLEOP_FILENAME": str(tables[0])})
    obs["gemm_table"] = str(tables[0]) if tables else None
    sys.path.insert(0, str(backend))
    try:
        import torch
        import torch.nn.functional as F
        import triton

        from core.inference import diffusion_native_w8a8_rdna as R
        from core.inference import diffusion_rdna_int8_tile_race as race

        dev = torch.device("cuda", 0)
        arch = R._card_arch(dev)
        obs.update({"torch": torch.__version__, "triton": triton.__version__, "hip": torch.version.hip,
                    "arch": arch, "platform": sys.platform, "module": R.__file__,
                    "race_mode": race.race_mode(), "race_tiles": [list(t) for t in race.RACE_TILES]})
        obs["prepare"] = R.prepare(dev)
        kern = R._kernels()

        def tile_fn(cfg, xq, xs, wq, ws, o, m, n, k):
            def f():
                R._launch_tile(cfg, xq, xs, wq, ws, None, o, m, n, k)
            return f

        def timed(fn, reps):
            ts = []
            for _ in range(reps):
                e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                e0.record()
                fn()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1))
            return st.median(ts)

        def race_arms(fns, rounds, reps):
            for f in fns.values():
                f()
            torch.cuda.synchronize()
            ms = {k: [] for k in fns}
            names = list(fns)
            for r in range(rounds):
                order = names[r % len(names):] + names[: r % len(names)]
                if r % 2:
                    order = order[::-1]
                for nm in order:
                    ms[nm].append(timed(fns[nm], reps))
            return {k: round(st.median(v), 4) for k, v in ms.items()}, {k: round(max(v) / min(v) - 1, 4) for k, v in ms.items()}

        def name(cfg):
            return "x".join(map(str, cfg))

        tiles = sweep_tiles()
        obs["sweep"] = [list(t) for t in tiles]
        g = torch.Generator(device = "cpu").manual_seed(0)
        for m, n, k, calls in SHAPES:
            if time.time() - t_start > a.budget_s:
                obs["errors"].append(f"budget hit before {m}x{n}x{k}")
                break
            t0 = time.time()
            today = tuple(R._mm_cfg(m, k, arch))
            row: dict = {"m": m, "n": n, "k": k, "calls": calls, "today": name(today)}
            xq = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
            wq = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
            xs = (torch.rand(m, 1, generator = g) * 1e-2 + 1e-4).to(dev)
            ws = (torch.rand(n, generator = g) * 1e-2 + 1e-4).to(dev)
            o_today = torch.empty((m, n), device = dev, dtype = torch.bfloat16)
            R._launch_tile(today, xq, xs, wq, ws, None, o_today, m, n, k)
            torch.cuda.synchronize()
            rs = slice(0, 512)
            acc = (xq[rs].double() @ wq.double().t()).float()
            ref = ((acc * xs[rs]) * ws.reshape(1, -1)).to(torch.bfloat16)
            row["today_vs_oracle_equal"] = bool(torch.equal(ref, o_today[rs]))
            del acc, ref
            fns, equal, failed = {}, {}, []

            def add(cfg):
                nm = name(cfg)
                if nm in fns or nm in [f[0] for f in failed]:
                    return
                o = torch.empty_like(o_today)
                f = tile_fn(cfg, xq, xs, wq, ws, o, m, n, k)
                try:
                    f()
                    torch.cuda.synchronize()
                except Exception as exc:  # noqa: BLE001 - a tile that does not build here
                    failed.append([nm, repr(exc)[:160]])
                    return
                equal[nm] = bool(torch.equal(o, o_today))
                fns[nm] = f

            add(today)
            for cfg in tiles:
                add(cfg)
            screen = {}
            for nm, f in fns.items():
                screen[nm] = round(timed(f, 3), 4)
            row["screen_ms"] = screen
            cands = [today] + [tuple(t) for t in race.RACE_TILES]
            ranked = sorted((nm for nm in screen if equal.get(nm)), key = lambda x: screen[x])
            for nm in ranked[:8]:
                cands.append(tuple(int(v) for v in nm.split("x")))
            for nm in ranked[:3]:
                c = [int(v) for v in nm.split("x")]
                for gm in (1, 2, 4, 16):
                    cands.append((c[0], c[1], c[2], gm, c[4], c[5]))
            for c in cands:
                add(c)
            finals = {}
            for c in cands:
                nm = name(c)
                if nm in fns:
                    finals[nm] = fns[nm]
            # bf16 dense reference at the same shape
            xb = torch.randn(m, k, generator = g).to(torch.bfloat16).to(dev)
            wb = (torch.randn(n, k, generator = g) * 0.02).to(torch.bfloat16).to(dev)
            finals["bf16_linear"] = lambda: F.linear(xb, wb)
            row["final_ms"], row["final_spread"] = race_arms(finals, a.rounds, a.reps)
            row["equal"] = {nm: equal.get(nm) for nm in finals if nm != "bf16_linear"}
            row["failed"] = failed
            ok = [nm for nm in row["final_ms"] if nm != "bf16_linear" and equal.get(nm)]
            best = min(ok, key = lambda x: row["final_ms"][x])
            row["best"], row["best_ms"], row["today_ms"] = best, row["final_ms"][best], row["final_ms"][name(today)]
            row["bf16_ms"] = row["final_ms"]["bf16_linear"]
            row["not_equal"] = [nm for nm, v in equal.items() if not v]
            row["n_compiled"], row["seconds"] = len(fns), round(time.time() - t0, 1)
            obs["rows"].append(row)
            save()
            del xq, wq, xs, ws, o_today, fns, finals, xb, wb
            torch.cuda.empty_cache()
        # per-step projection: sum(calls * ms) for today / best / bf16
        tot = {"today": 0.0, "best": 0.0, "bf16": 0.0}
        for r in obs["rows"]:
            tot["today"] += r["calls"] * r["today_ms"]
            tot["best"] += r["calls"] * r["best_ms"]
            tot["bf16"] += r["calls"] * r["bf16_ms"]
        obs["per_step_gemm_ms"] = {k_: round(v, 1) for k_, v in tot.items()}
        obs["verdict"] = "ok" if len(obs["rows"]) == len(SHAPES) else "partial"
    except Exception as exc:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = traceback.format_exc()[-2000:]
    obs["seconds"] = round(time.time() - t_start, 1)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
