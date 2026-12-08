#!/usr/bin/env python3
"""On-card facts for the MiniMax-H3 fused q/k RMSNorm + RoPE kernel, from ONE tree (base or head). Observes only.

  python qk_micro.py --root STUDIO_BACKEND --out JSON [--seqs 1280,4352] [--heads 56] [--dim 128] [--rot 96]

Records: the gate (``_triton_ok`` / ``rocm_qk_rope_enabled``), a raw launch of each form bypassing the gate (base: the
HIP JIT error), the device check (``_check``: exact / oracle / race, eager and once), the batched check (B=2), and at
H3-Image shapes the per-call time of the stock chain against each form plus every form's float64-oracle error, its
bitwise equality to the stock chain and the count of differing elements.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--seqs", default = "1280,4352")
    ap.add_argument("--heads", type = int, default = 56)
    ap.add_argument("--dim", type = int, default = 128)
    ap.add_argument("--rot", type = int, default = 96)
    ap.add_argument("--reps", type = int, default = 30)
    a = ap.parse_args()
    out = Path(a.out)
    rec: dict = {"root": a.root}

    def save():
        out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, str(Path(a.root).resolve()))
    try:
        import torch
        import torch.nn.functional as F

        from core.inference import video_minimax_h3_qknorm as Q

        rec["module"] = Q.__file__
        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        try:
            import triton
            rec["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            rec["triton"] = repr(exc)[:200]
        dev = torch.device("cuda", 0)
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        bf = torch.bfloat16
        probe = torch.empty(1, 8, 4, a.dim, device = dev, dtype = bf)
        rec["triton_ok"] = bool(Q._triton_ok(probe))
        fn = getattr(Q, "rocm_qk_rope_enabled", None)
        rec["rocm_qk_rope_enabled"] = None if fn is None else bool(fn())
        rec["fused_rms_norm_kernel"] = bool(Q.torch_fused_rms_norm_on_cuda())
        save()

        g = torch.Generator(device = "cpu").manual_seed(5)

        def inputs(seq: int, batch: int = 1, strided: bool = False):
            if strided:
                qkv = torch.randn(batch, seq, 3 * a.heads * a.dim, generator = g)
                x = qkv.to(bf).to(dev)[..., : a.heads * a.dim].unflatten(-1, (a.heads, a.dim))
            else:
                x = (torch.randn(batch, seq, a.heads, a.dim, generator = g) * 3 + 0.2).to(bf).to(dev)
            w = (1 + 0.2 * torch.randn(a.dim, generator = g)).to(bf).to(dev)
            ang = torch.rand(seq, a.rot // 2, generator = g) * 60
            ang = torch.cat((ang, ang), -1).to(dev)
            return x, w, ang.cos(), ang.sin()

        # a raw launch of each form, the gate bypassed: base shows the HIP JIT failure here
        x, w, c, s = inputs(64)
        rec["raw_launch"] = {}
        for rounding in Q.ROUNDINGS:
            for norm in (True, False):
                key = f"{rounding}_{'fused' if norm else 'rope'}"
                try:
                    xin = x if norm else F.rms_norm(x, (a.dim,), w, 1e-5)
                    got = Q._launch(xin, w, c, s, 1e-5, norm = norm, rounding = rounding)
                    torch.cuda.synchronize()
                    ref = Q.reference_qk_norm_rope(x, w, c, s, 1e-5, rounding, exact = True)
                    rec["raw_launch"][key] = {"ok": True, "equal_to_stock": bool(torch.equal(got, ref)),
                                              "diff_elems": int((got != ref).sum().item())}
                except Exception as exc:  # noqa: BLE001
                    rec["raw_launch"][key] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:600]}
        save()

        # the device check, as Studio runs it
        rec["check"] = {}
        for rounding in Q.ROUNDINGS:
            try:
                t0 = time.perf_counter()
                rec["check"][rounding] = Q._check(dev, bf, a.dim, a.rot, rounding)
                rec["check"][rounding]["seconds"] = round(time.perf_counter() - t0, 2)
            except Exception as exc:  # noqa: BLE001
                rec["check"][rounding] = {"error": f"{type(exc).__name__}: {exc}"[:600]}
        rec["check_batch"] = {}
        for rounding in Q.ROUNDINGS:
            for form in Q.MODES:
                try:
                    rec["check_batch"][f"{rounding}_{form}"] = bool(Q._check_batch(dev, bf, a.dim, a.rot, form, rounding))
                except Exception as exc:  # noqa: BLE001
                    rec["check_batch"][f"{rounding}_{form}"] = f"{type(exc).__name__}: {exc}"[:300]
        save()

        def timed(fn, reps):
            for _ in range(3):
                fn()
            ts = []
            for _ in range(reps):
                e0, e1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                e0.record()
                fn()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1))
            ts.sort()
            return {"median_ms": round(ts[len(ts) // 2], 4), "min_ms": round(ts[0], 4), "max_ms": round(ts[-1], 4)}

        # H3-Image shapes: per-call time and accuracy of each form against the stock chain and the float64 oracle
        rec["shapes"] = {}
        for seq in [int(v) for v in a.seqs.split(",") if v]:
            for batch in (1, 2):
                x, w, c, s = inputs(seq, batch)
                row: dict = {}
                for rounding in Q.ROUNDINGS:
                    stock = lambda: Q.reference_qk_norm_rope(x, w, c, s, 1e-5, rounding)  # noqa: E731
                    row[f"{rounding}_stock"] = timed(stock, a.reps)
                    ref = stock()
                    oracle = Q.oracle_qk_norm_rope(x, w, c, s, 1e-5) if hasattr(Q, "oracle_qk_norm_rope") else None
                    if oracle is not None:
                        row[f"{rounding}_stock"]["oracle_err"] = float((ref.double() - oracle).abs().max())
                    for form in Q.MODES:
                        norm = form == "fused"

                        def run(norm = norm, rounding = rounding):
                            xin = x if norm else F.rms_norm(x, (a.dim,), w, 1e-5)
                            return Q._launch(xin, w, c, s, 1e-5, norm = norm, rounding = rounding)

                        try:
                            got = run()
                            torch.cuda.synchronize()
                            cell = timed(run, a.reps)
                            cell["equal_to_stock"] = bool(torch.equal(got, ref))
                            cell["diff_elems"] = int((got != ref).sum().item())
                            cell["max_abs_vs_stock"] = float((got.float() - ref.float()).abs().max())
                            if oracle is not None:
                                cell["oracle_err"] = float((got.double() - oracle).abs().max())
                            row[f"{rounding}_{form}"] = cell
                        except Exception as exc:  # noqa: BLE001
                            row[f"{rounding}_{form}"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                rec["shapes"][f"B{batch}_S{seq}_H{a.heads}_D{a.dim}_R{a.rot}"] = row
                save()
        rec["stats"] = dict(Q.STATS)
        rec["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:2000]
        rec["traceback"] = traceback.format_exc()[-4000:]
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
