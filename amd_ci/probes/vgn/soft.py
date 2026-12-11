#!/usr/bin/env python3
"""VAE attention softmax share (ledger I-db81e346), one process: Studio's ROCm attention chunk mode from --backend on a
bf16 decode at 1024^2, then
  - how many attention calls take half_math_sdpa (aten._safe_softmax) per decode;
  - decode ms with the stock half_math_sdpa vs a copy that calls plain softmax, interleaved (S P S P ...);
  - on the captured real q / k / v: _safe_softmax vs softmax kernel ms, and whether softmax and the whole attention
    output are bitwise identical.
  python soft.py --model klein|q21 --backend <tree>/studio/backend --work DIR --out o.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required = True)
    ap.add_argument("--backend", required = True)
    ap.add_argument("--work", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--res", type = int, default = 1024)
    ap.add_argument("--rounds", type = int, default = 4)
    a = ap.parse_args()
    out = Path(a.out)
    res: dict = {"model": a.model}
    try:
        sys.path.insert(0, a.backend)
        import torch
        import decode as D
        from core.inference import diffusion_vae_attn_chunked as AC  # noqa: PLC0415
        res["studio_file"] = AC.__file__
        vae = D.load_vae(a.model, torch.bfloat16)
        z = torch.load(Path(a.work) / f"latent_{a.model}_{a.res}.pt").to("cuda", torch.bfloat16)
        res["patched"] = int(AC.install(vae, None, None))
        stock = AC.half_math_sdpa

        def plain(q, k, v, scale = None):
            s = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
            root = math.sqrt(abs(s))
            attn = torch.matmul(q * (-root if s < 0 else root), k.transpose(-2, -1) * root)
            return torch.matmul(attn.softmax(-1), v)

        seen = []

        def spy(q, k, v, scale = None):
            if not seen:
                seen.append((q.clone(), k.clone(), v.clone(), scale))
            else:
                seen.append(None)
            return stock(q, k, v, scale)

        AC.half_math_sdpa = spy
        with torch.inference_mode():
            vae.decode(z, return_dict = False)[0]
        res["half_math_calls_per_decode"] = len(seen)
        res["q_shape"] = list(seen[0][0].shape) if seen else None

        def timed(fn):
            AC.half_math_sdpa = fn
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode():
                y = vae.decode(z, return_dict = False)[0]
            torch.cuda.synchronize()
            return (time.perf_counter() - t) * 1e3, y

        timed(stock)
        timed(plain)  # warm both
        ms = {"safe": [], "plain": []}
        ys = {}
        for r in range(a.rounds):
            for name in (("safe", "plain") if r % 2 == 0 else ("plain", "safe")):
                t, y = timed(stock if name == "safe" else plain)
                ms[name].append(t)
                ys[name] = y
        AC.half_math_sdpa = stock
        res["decode_ms"] = ms
        res["decode_med_ms"] = {k: st.median(v) for k, v in ms.items()}
        res["decode_equal_plain_vs_safe"] = bool(torch.equal(ys["safe"], ys["plain"]))
        if seen:
            q, k, v, scale = seen[0]
            s = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
            root = math.sqrt(abs(s))
            with torch.inference_mode():
                rows = q.shape[-2]
                # the call as made: chunked over query rows when the fp32 score tile is over the budget
                budget = AC.score_budget_bytes()
                per_row = max(1, AC._score_bytes(q, k) // max(1, rows))
                take = max(1, min(rows, budget // per_row))
                qs = q[..., :take, :]
                attn = torch.matmul(qs * root, k.transpose(-2, -1) * root)
                res["score_tile_shape"] = list(attn.shape)
                res["chunks_per_call"] = math.ceil(rows / take)
                a_safe = torch.ops.aten._safe_softmax(attn, -1)
                a_plain = attn.softmax(-1)
                res["softmax_bitwise_equal"] = bool(torch.equal(a_safe, a_plain))
                res["softmax_max_abs"] = float((a_safe.float() - a_plain.float()).abs().max())
                res["attn_out_bitwise_equal"] = bool(torch.equal(stock(q, k, v, scale), plain(q, k, v, scale)))
                kt = {}
                for name, fn in (("safe", lambda: torch.ops.aten._safe_softmax(attn, -1)),
                                 ("plain", lambda: attn.softmax(-1))):
                    fn()
                    times = []
                    for _ in range(10):
                        e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                        e0.record()
                        fn()
                        e1.record()
                        torch.cuda.synchronize()
                        times.append(e0.elapsed_time(e1))
                    kt[name] = st.median(times)
                res["softmax_tile_ms"] = kt
                n = res["half_math_calls_per_decode"] * res["chunks_per_call"]
                res["softmax_ms_per_decode"] = {k2: v2 * n for k2, v2 in kt.items()}
                dm = res["decode_med_ms"]["safe"]
                res["safe_softmax_share_of_decode"] = kt["safe"] * n / dm
                res["saving_share_of_decode"] = (kt["safe"] - kt["plain"]) * n / dm
        res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-3000:]
    out.write_text(json.dumps(res, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
