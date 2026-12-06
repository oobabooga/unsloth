"""zoo #3319 checks on gfx1151 (installed unsloth_zoo). Prints 'Z3319 {json}'.
A. Grouped GEMM microbench, loop (UNSLOTH_MOE_GROUPED_TRITON=0) vs Triton (=1), interleaved, per shape / rows / weight
   layout: forward under no_grad, and forward + backward (dX only, frozen weight). Records what auto would route.
B. Folded LoRA kernel (generic_grouped_mm_lora, the second-segment path) vs fp64 reference, bf16, ranks 16 / 64 / 128,
   both weight layouts, plus forward timing fold vs separated (base GEMM + rank GEMMs + add)."""
import json
import os
import statistics
import sys
import time

import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

torch.set_num_threads(8)
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG  # noqa: E402
from unsloth_zoo.temporary_patches import moe_utils as MU  # noqa: E402

dev = torch.device("cuda", 0)
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1500
T0 = time.time()
p = torch.cuda.get_device_properties(0)
res = {"arch": getattr(p, "gcnArchName", None), "torch": torch.__version__, "zoo_file": MU.__file__,
       "cap": list(torch.cuda.get_device_capability(0)), "bench": [], "fold": []}


def set_mode(mode):
    if mode is None:
        os.environ.pop("UNSLOTH_MOE_GROUPED_TRITON", None)
    else:
        os.environ["UNSLOTH_MOE_GROUPED_TRITON"] = mode
    MU._TRITON_GROUPED_MM_POLICY.clear()


def offsets_for(M, E):
    counts = torch.full((E,), M // E, dtype=torch.int32)
    counts[: M - int(counts.sum())] += 1
    return torch.cumsum(counts, 0, dtype=torch.int32).to(dev)


def timeit(fn, iters=15, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


SHAPES = [  # E, K, N (K = input width of this GEMM)
    (512, 2560, 1280), (512, 1280, 2560),
    (128, 2048, 1536), (128, 768, 2048),
    (64, 2048, 2048), (64, 1024, 2048),
]
ROWS = ["decode", 8, 16, 32, 64]
g = torch.Generator(device="cpu").manual_seed(0)
for E, K, N in SHAPES:
    for rows in ROWS:
        if time.time() - T0 > budget:
            res["bench"].append({"E": E, "K": K, "N": N, "rows": rows, "skipped": "budget"})
            continue
        M = 8 if rows == "decode" else rows * E
        offs = offsets_for(M, E)
        x = (torch.randn(M, K, generator=g) * 0.5).to(dev, torch.bfloat16)
        w_store = {"t": (torch.randn(E, N, K, generator=g) * 0.02).to(dev, torch.bfloat16),
                   "c": (torch.randn(E, K, N, generator=g) * 0.02).to(dev, torch.bfloat16)}
        dy = torch.randn(M, N, generator=g).to(dev, torch.bfloat16)
        for layout, ws in w_store.items():
            w = ws.transpose(-2, -1) if layout == "t" else ws
            rec = {"E": E, "K": K, "N": N, "rows": rows, "M": M, "layout": layout}
            set_mode(None)
            rec["auto_routes_triton"] = bool(MU._triton_grouped_mm_wanted(x, w))
            try:
                times = {"0": {"fwd": [], "train": []}, "1": {"fwd": [], "train": []}}
                outs = {}
                for rep in range(3):
                    for mode in ("0", "1") if rep % 2 == 0 else ("1", "0"):
                        set_mode(mode)
                        c0 = MG.GENERIC_CALLS["gemm"]
                        with torch.no_grad():
                            times[mode]["fwd"].append(timeit(lambda: MU._grouped_mm_with_backward_fix(x, w, offs)))
                            outs[mode] = MU._grouped_mm_with_backward_fix(x, w, offs).float()
                        rec[f"engaged_{mode}"] = MG.GENERIC_CALLS["gemm"] - c0
                        xg = x.detach().requires_grad_(True)

                        def train():
                            y = MU._grouped_mm_with_backward_fix(xg, w, offs)
                            y.backward(dy)
                            xg.grad = None
                        times[mode]["train"].append(timeit(train, iters=10))
                rec["ms"] = {m: {k: [round(v, 3) for v in vs] for k, vs in d.items()} for m, d in times.items()}
                med = {m: {k: statistics.median(vs) for k, vs in d.items()} for m, d in times.items()}
                rec["fwd_triton_over_loop_speed"] = round(med["0"]["fwd"] / med["1"]["fwd"], 3)
                rec["train_triton_over_loop_speed"] = round(med["0"]["train"] / med["1"]["train"], 3)
                bwd0 = med["0"]["train"] - med["0"]["fwd"]
                bwd1 = med["1"]["train"] - med["1"]["fwd"]
                rec["bwd_triton_over_loop_speed"] = round(bwd0 / bwd1, 3) if bwd1 > 0 else None
                rec["max_rel_diff"] = float(((outs["1"] - outs["0"]).abs().max() / outs["0"].abs().max().clamp_min(1e-6)).item())
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:500]
            res["bench"].append(rec)
            print("BENCH", json.dumps({k: rec.get(k) for k in ("E", "K", "N", "rows", "layout", "auto_routes_triton",
                  "fwd_triton_over_loop_speed", "train_triton_over_loop_speed", "error")}), flush=True)
        del x, w_store, dy
        torch.cuda.empty_cache()
set_mode(None)

# B. fold parity + timing
for E, K, N, rows in ((128, 2048, 1536, 32), (512, 1280, 2560, 40), (64, 2048, 2048, 64)):
    M = rows * E
    offs = offsets_for(M, E)
    counts = torch.diff(offs, prepend=torch.zeros(1, dtype=torch.int32, device=dev)).long()
    e_of = torch.repeat_interleave(torch.arange(E, device=dev), counts)
    x = (torch.randn(M, K, generator=g) * 0.5).to(dev, torch.bfloat16)
    w_nk = (torch.randn(E, N, K, generator=g) * 0.02).to(dev, torch.bfloat16)
    for r in (16, 64, 128):
        a = (torch.randn(E, K, r, generator=g) * 0.02).to(dev, torch.bfloat16)
        b = (torch.randn(E, r, N, generator=g) * 0.02).to(dev, torch.bfloat16)
        s = 2.0
        for layout in ("t", "c"):
            w = w_nk.transpose(-2, -1) if layout == "t" else w_nk.transpose(-2, -1).contiguous()
            rec = {"E": E, "K": K, "N": N, "rows": rows, "r": r, "layout": layout}
            try:
                t_in = MU._grouped_mm_eager(x, a, offs)
                c0 = MG.LORA_CALLS["fold"]
                y = MG.generic_grouped_mm_lora(x, w, offs, t_in, b, s).double()
                rec["fold_calls"] = MG.LORA_CALLS["fold"] - c0
                ref = torch.zeros(M, N, dtype=torch.float64, device=dev)
                xd, td = x.double(), t_in.double()
                for e in range(E):
                    m = e_of == e
                    if m.any():
                        ref[m] = xd[m] @ w[e].double() + s * (td[m] @ b[e].double())
                rec["max_err_rel"] = float(((y - ref).abs().max() / ref.abs().max()).item())
                base = MU._grouped_mm_eager(x, w, offs).double() + s * MU._grouped_mm_eager(t_in, b, offs).double()
                rec["separated_err_rel"] = float(((base - ref).abs().max() / ref.abs().max()).item())
                rec["finite"] = bool(torch.isfinite(y).all().item())
                rec["fold_ms"] = round(timeit(lambda: MG.generic_grouped_mm_lora(x, w, offs, t_in, b, s)), 3)
                rec["separated_loop_ms"] = round(timeit(lambda: MU._grouped_mm_eager(x, w, offs) + MU._grouped_mm_eager(t_in, b, offs) * s), 3)
            except Exception as e:  # noqa: BLE001
                rec["error"] = repr(e)[:500]
            res["fold"].append(rec)
            print("FOLD", json.dumps(rec), flush=True)
# C. The branch's extended self-check (fold + accumulate added) run on this device with installed kernels.
try:
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parent / "z3319_mg_head_src.txt").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_self_check_generic")
    ns = dict(MG.__dict__)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "self_check_head", "exec"), ns)
    t = time.time()
    ns["_self_check_generic"](dev)
    torch.cuda.synchronize()
    res["head_self_check"] = {"ok": True, "s": round(time.time() - t, 2)}
except Exception as e:  # noqa: BLE001
    res["head_self_check"] = {"ok": False, "error": repr(e)[:500]}
print("SELFCHECK", json.dumps(res["head_self_check"]), flush=True)
res["total_s"] = round(time.time() - T0, 1)
print("Z3319 " + json.dumps(res), flush=True)
