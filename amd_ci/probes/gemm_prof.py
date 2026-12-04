"""Per-linear W8A8 (RDNA Triton rotq + int8 GEMM) vs bf16 F.linear at FLUX.3 klein 1024^2 shapes on gfx1151, plus
peak bf16 / int8 matrix rates. Observes only; writes JSON to --out (updated after every shape)."""
import argparse, json, os, platform, statistics, subprocess, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="main", choices=["main", "tunableop"])
ap.add_argument("--reps", type=int, default=25)
a = ap.parse_args()
sys.path.insert(0, a.backend)
import torch
import torch.nn.functional as F

res = {"mode": a.mode, "platform": sys.platform, "torch": torch.__version__, "hip": torch.version.hip,
       "env": {k: v for k, v in os.environ.items() if k.startswith(("PYTORCH_TUNABLEOP", "UNSLOTH", "HIP", "TORCH_ROCM"))},
       "rows": [], "peak": [], "errors": []}
try:
    import triton
    res["triton"] = triton.__version__
except Exception as e:  # noqa
    res["triton"] = repr(e)
dev = torch.device("cuda", 0)
res["arch"] = torch.cuda.get_device_properties(0).gcnArchName
res["cu"] = torch.cuda.get_device_properties(0).multi_processor_count


def dump():
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


def bench(fn, reps=None, warm=5):
    reps = reps or a.reps
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); e.synchronize()
        ts.append(s.elapsed_time(e))
    return round(statistics.median(ts), 4), round(min(ts), 4)


# FLUX.3 klein (hidden 3072, 5 double + 28 single blocks, mlp 3x SwiGLU), 1024^2 = 4096 image tokens, 512 text tokens
SHAPES = [
    # name, M, N, K, calls per step
    ("dbl_img_qkv", 4096, 9216, 3072, 5), ("dbl_img_out", 4096, 3072, 3072, 5),
    ("dbl_img_ff_in", 4096, 18432, 3072, 5), ("dbl_img_ff_out", 4096, 3072, 9216, 5),
    ("dbl_txt_qkv", 512, 9216, 3072, 5), ("dbl_txt_out", 512, 3072, 3072, 5),
    ("dbl_txt_ff_in", 512, 18432, 3072, 5), ("dbl_txt_ff_out", 512, 3072, 9216, 5),
    ("sgl_qkv_mlp", 4608, 27648, 3072, 28), ("sgl_out", 4608, 3072, 12288, 28),
]
if a.mode == "tunableop":
    for name, m, n, k, c in SHAPES:
        try:
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
            b = torch.randn(n, device=dev, dtype=torch.bfloat16)
            res["rows"].append({"name": name, "M": m, "N": n, "K": k, "calls": c,
                                "bf16_tunableop_ms": bench(lambda: F.linear(x, w, b))})
        except Exception:
            res["errors"].append(traceback.format_exc()[-1500:])
        dump()
    sys.exit(0)

try:
    from core.inference import diffusion_native_w8a8_rdna as R
    from core.inference import diffusion_rdna_int8_tile_race as race
    res["prepare"] = R.prepare(dev)
    res["state"] = R.state()
    res["cfg"] = {k: list(v) for k, v in R._CFG.items()}
except Exception:
    res["errors"].append("import/prepare: " + traceback.format_exc()[-2000:])
    dump()
    raise
dump()
TILES = [None] + list(race.RACE_TILES) + [(128, 128, 64, 8, 8, 2), (128, 128, 128, 8, 8, 1), (64, 64, 128, 8, 4, 2),
                                          (128, 256, 64, 8, 8, 2), (256, 128, 64, 8, 8, 2), (64, 128, 64, 8, 4, 2),
                                          (128, 128, 256, 8, 8, 1)]


def wquant(w):
    ws = (w.float().abs().amax(1).clamp(min=1e-12) / 127.0)
    wq = torch.round(w.float() / ws[:, None]).clamp(-127, 127).to(torch.int8)
    return wq.contiguous(), ws.contiguous()


for name, m, n, k, c in SHAPES:
    row = {"name": name, "M": m, "N": n, "K": k, "calls": c}
    try:
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
        b = torch.randn(n, device=dev, dtype=torch.bfloat16)
        row["bf16_ms"] = bench(lambda: F.linear(x, w, b))
        row["bf16_nobias_ms"] = bench(lambda: torch.mm(x, w.t()))
        wq, ws = wquant(w)
        row["rotq_ms"] = bench(lambda: R._rotq_launch(x, 256))
        row["quant_norot_ms"] = bench(lambda: R._rotq_launch(x, 0))
        xq, xs = R._rotq_launch(x, 256)
        out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
        default = R._mm_cfg(m, k)
        row["default_tile"] = list(default)
        tiles = {}
        for t in TILES:
            cfg = default if t is None else t
            key = "default" if t is None else "x".join(map(str, t))
            try:
                tiles[key] = bench(lambda: R._launch_tile(cfg, xq, xs, wq, ws, b, out, m, n, k))
            except Exception as e:  # noqa
                tiles[key] = repr(e)[:200]
        row["mm_tiles_ms"] = tiles
        row["mm_op_ms"] = bench(lambda: R.w8a8_mm(xq, xs, wq, ws, b, torch.bfloat16))
        row["rotq_op_ms"] = bench(lambda: R.rotq(x, 256))
        try:
            row["int_mm_ms"] = bench(lambda: torch._int_mm(xq, wq.t()))
        except Exception as e:  # noqa
            row["int_mm_ms"] = repr(e)[:200]
        # accuracy of the int8 output vs bf16 (sanity: the kernel ran)
        ref = F.linear(x, w, b).float()
        got = R.w8a8_mm(xq, xs, wq, ws, b, torch.bfloat16).float()
        row["rel_l2"] = float((got - ref).norm() / ref.norm())
        del x, w, b, wq, ws, xq, xs, out
        torch.cuda.empty_cache()
    except Exception:
        row["error"] = traceback.format_exc()[-1500:]
    res["rows"].append(row)
    dump()

# peak rates
for sz in (4096, 8192):
    pk = {"size": sz}
    try:
        x = torch.randn(sz, sz, device=dev, dtype=torch.bfloat16)
        w = torch.randn(sz, sz, device=dev, dtype=torch.bfloat16)
        t = bench(lambda: torch.mm(x, w.t()), reps=10)
        pk["bf16_ms"] = t; pk["bf16_tflops"] = round(2 * sz ** 3 / (t[1] * 1e-3) / 1e12, 2)
        xq = torch.randint(-127, 128, (sz, sz), device=dev, dtype=torch.int8)
        wq = torch.randint(-127, 128, (sz, sz), device=dev, dtype=torch.int8)
        try:
            t = bench(lambda: torch._int_mm(xq, wq.t()), reps=10)
            pk["int_mm_ms"] = t; pk["int_mm_tops"] = round(2 * sz ** 3 / (t[1] * 1e-3) / 1e12, 2)
        except Exception as e:  # noqa
            pk["int_mm"] = repr(e)[:200]
        xs = torch.ones(sz, 1, device=dev); ws = torch.ones(sz, device=dev)
        out = torch.empty(sz, sz, device=dev, dtype=torch.bfloat16)
        best = None
        for t_ in [R._mm_cfg(sz, sz)] + list(race.RACE_TILES) + [(128, 128, 64, 8, 8, 2), (128, 256, 64, 8, 8, 2), (256, 128, 64, 8, 8, 2)]:
            try:
                tt = bench(lambda: R._launch_tile(t_, xq, xs, wq, ws, None, out, sz, sz, sz), reps=10)
                if best is None or tt[1] < best[1][1]:
                    best = (t_, tt)
            except Exception:
                pass
        if best:
            pk["triton_int8_best"] = [list(best[0]), best[1]]
            pk["triton_int8_tops"] = round(2 * sz ** 3 / (best[1][1] * 1e-3) / 1e12, 2)
        del x, w, xq, wq, out
        torch.cuda.empty_cache()
    except Exception:
        pk["error"] = traceback.format_exc()[-1500:]
    res["peak"].append(pk)
    dump()

# per-step totals (linears only)
tot = {"bf16": 0.0, "int8_default": 0.0, "int8_best_tile": 0.0, "rotq": 0.0}
for r in res["rows"]:
    if "bf16_ms" not in r:
        continue
    c = r["calls"]
    tot["bf16"] += c * r["bf16_ms"][0]
    tot["rotq"] += c * r["rotq_ms"][0]
    d = r["mm_tiles_ms"].get("default")
    if isinstance(d, list):
        tot["int8_default"] += c * (d[0] + r["rotq_ms"][0])
    good = [v[0] for v in r["mm_tiles_ms"].values() if isinstance(v, list)]
    if good:
        tot["int8_best_tile"] += c * (min(good) + r["rotq_ms"][0])
res["per_step_linear_ms"] = {k: round(v, 2) for k, v in tot.items()}
dump()
