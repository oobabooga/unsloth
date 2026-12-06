"""gfx1151 per-shape microbench at FLUX.3 klein / Qwen-Image-2.1 linear shapes, from one Studio checkout.

--mode main: the RDNA W8A8 path (rotate + act quant ``rotq_rows`` at several tile configs, plus a Kronecker-split
prototype of the same rotation; int8 GEMM at its default and race tiles), the weight-only int8 path (rotate + dequant
+ bf16 F.linear) and plain bf16 F.linear, with bit-equality of every variant against the shipped one.
--mode tunableop: bf16 F.linear only, PyTorch TunableOp tuning on (the best hipBLASLt solution per shape: an upper
bound for the bf16 arm). Observes only; JSON to --out, rewritten after every shape."""
import argparse
import json
import os
import statistics
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--mode", default = "main", choices = ["main", "tunableop"])
ap.add_argument("--reps", type = int, default = 20)
a = ap.parse_args()
sys.path.insert(0, a.backend)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

res = {"mode": a.mode, "platform": sys.platform, "torch": torch.__version__, "hip": torch.version.hip,
       "env": {k: v for k, v in os.environ.items() if k.startswith(("PYTORCH_TUNABLEOP", "UNSLOTH", "TRITON"))},
       "rotq": [], "gemm": [], "errors": [], "t0": time.time()}
try:
    import triton
    res["triton"] = triton.__version__
except Exception as e:  # noqa: BLE001
    res["triton"] = repr(e)
dev = torch.device("cuda", 0)
props = torch.cuda.get_device_properties(0)
res["arch"] = getattr(props, "gcnArchName", "")
res["cu"] = props.multi_processor_count


def dump():
    res["elapsed_s"] = round(time.time() - res["t0"], 1)
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1)


def bench(fn, reps = None, warm = 3):
    reps = reps or a.reps
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return [round(statistics.median(ts), 4), round(min(ts), 4)]


def bits(t):
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32}[t.element_size()])


# (family, M, N, K): FLUX.3 klein hidden 3072 / SwiGLU 9216, 4096 image + 80 text tokens, x2 for klein base CFG;
# Qwen-Image-2.1 hidden 4096 / MLP 12288. N x K as the RDNA tile race logs them on gfx1151.
KLEIN_NK = [(3072, 3072), (9216, 3072), (18432, 3072), (3072, 9216)]
QWEN_NK = [(4096, 4096), (12288, 4096), (24576, 4096), (4096, 12288)]
GEMMS = [("klein", m, n, k) for m in (4176, 8352) for n, k in KLEIN_NK] + [("qwen", 4176, n, k) for n, k in QWEN_NK]
ROTQ = [("klein", m, k) for m in (4176, 8352) for k in (3072, 9216)] + [("qwen", 4176, k) for k in (4096, 12288)]

if a.mode == "tunableop":
    for fam, m, n, k in GEMMS:
        row = {"family": fam, "M": m, "N": n, "K": k}
        try:
            x = torch.randn(m, k, device = dev, dtype = torch.bfloat16)
            w = torch.randn(n, k, device = dev, dtype = torch.bfloat16) * 0.02
            row["bf16_tuned_ms"] = bench(lambda: F.linear(x, w))
            del x, w
        except Exception:  # noqa: BLE001
            row["error"] = traceback.format_exc()[-1500:]
        res["gemm"].append(row)
        dump()
    try:
        tun = torch.cuda.tunable
        res["tunable_enabled"] = bool(tun.is_enabled())
    except Exception as e:  # noqa: BLE001
        res["tunable_enabled"] = repr(e)
    dump()
    sys.exit(0)

try:
    from core.inference import diffusion_native_w8a8_rdna as R
    from core.inference import diffusion_rdna_int8_tile_race as race
    from core.inference.diffusion_convrot import build_convrot_hadamard
    res["module_file"] = R.__file__
    res["prepare"] = R.prepare(dev)
    res["state"] = R.state()
    res["cfg"] = {k_: list(v) for k_, v in R._CFG.items()}
    res["race_tiles"] = [list(t) for t in race.RACE_TILES]
except Exception:  # noqa: BLE001
    res["errors"].append("import/prepare: " + traceback.format_exc()[-2000:])
    dump()
    raise
dump()
kern = R._kernels()
import triton as triton_  # noqa: E402
import triton.language as tl  # noqa: E402


@triton_.jit(do_not_specialize = ["M"])
def rotq_kron(x_ptr, h_ptr, q_ptr, s_ptr, M, NG, stride_xm,
              BLOCK_M: tl.constexpr, ROWS: tl.constexpr, ROWS_P2: tl.constexpr):
    """Prototype: the g256 ConvRot rotation as H16 (x) H16 (two 16-wide dots), then the shipped row quant."""
    pid = tl.program_id(0)
    t = tl.arange(0, BLOCK_M)
    lr = t // NG
    gi = t % NG
    row = pid.to(tl.int64) * ROWS + lr
    live = (lr < ROWS) & (row < M)
    row_c = tl.where(live, row, 0)
    offs = tl.arange(0, 256)
    x = tl.load(x_ptr + row_c[:, None] * stride_xm + gi[:, None] * 256 + offs[None, :], mask = live[:, None],
                other = 0.0)
    i16 = tl.arange(0, 16)
    h = tl.load(h_ptr + i16[:, None] * 16 + i16[None, :])
    x3 = tl.reshape(x, (BLOCK_M * 16, 16))
    t1 = tl.dot(x3, h, out_dtype = tl.float32)
    t1 = tl.reshape(t1, (BLOCK_M, 16, 16))
    t1 = tl.permute(t1, (0, 2, 1))
    t1 = tl.reshape(t1, (BLOCK_M * 16, 16))
    t2 = tl.dot(t1, h.to(tl.float32), input_precision = "ieee", out_dtype = tl.float32)
    t2 = tl.reshape(t2, (BLOCK_M, 16, 16))
    t2 = tl.permute(t2, (0, 2, 1))
    z = tl.reshape(t2, (BLOCK_M, 256))
    z = z.to(x_ptr.dtype.element_ty).to(tl.float32)
    j = tl.arange(0, ROWS_P2)
    sel = lr[:, None] == j[None, :]
    amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
    s = tl.maximum(amax, 1e-12) * 0.007874015748031496
    inv = (1.0 / s.to(tl.float64)).to(tl.float32)
    inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
    p = (z * inv_t[:, None] + 12582912.0) - 12582912.0
    p = tl.minimum(tl.maximum(p, -127.0), 127.0)
    tl.store(q_ptr + row_c[:, None] * (NG * 256) + gi[:, None] * 256 + offs[None, :], p.to(tl.int8),
             mask = live[:, None])
    srow = pid.to(tl.int64) * ROWS + j
    tl.store(s_ptr + srow, s, mask = (j < ROWS) & (srow < M))


def rotq_cfg_launch(x2, base_bm, bk, warps, stages, h):
    m, k = x2.shape
    g, ng = 256, k // 256
    bm = base_bm
    while bm < ng:
        bm *= 2
    rows = bm // ng
    q = torch.empty((m, k), device = x2.device, dtype = torch.int8)
    s = torch.empty((m, 1), device = x2.device, dtype = torch.float32)
    R._launch_rotq(kern, x2, h, q, s, m, ng, g, bm, bk, rows, 256, warps, stages)
    return q, s


def kron_launch(x2, base_bm, warps, h16):
    m, k = x2.shape
    ng = k // 256
    bm = base_bm
    while bm < ng:
        bm *= 2
    rows = bm // ng
    q = torch.empty((m, k), device = x2.device, dtype = torch.int8)
    s = torch.empty((m, 1), device = x2.device, dtype = torch.float32)
    with torch.cuda.device(x2.device):
        rotq_kron[(triton_.cdiv(m, rows),)](x2, h16, q, s, m, ng, x2.stride(0), BLOCK_M = bm, ROWS = rows,
                                            ROWS_P2 = max(triton_.next_power_of_2(rows), 16), num_warps = warps,
                                            num_stages = 1, enable_fp_fusion = False)
    return q, s


ROTQ_CFGS = [(64, 32, 4, 1), (128, 32, 4, 1), (128, 32, 8, 1), (128, 64, 8, 1), (64, 64, 4, 1), (64, 32, 8, 1),
             (256, 32, 8, 1), (64, 128, 4, 1), (128, 128, 8, 1), (64, 32, 4, 2)]
KRON_CFGS = [(16, 4), (32, 4), (64, 4), (64, 8), (128, 8)]
for fam, m, k in ROTQ:
    row = {"family": fam, "M": m, "K": k, "cfg": {}, "kron": {}}
    try:
        torch.manual_seed(0)
        x = torch.randn(m, k, device = dev, dtype = torch.bfloat16) * 3
        x[::97] *= 40  # a few outlier rows, as DiT activations have
        h = build_convrot_hadamard(256, device = dev, dtype = torch.bfloat16)
        h16 = build_convrot_hadamard(16, device = dev, dtype = torch.bfloat16)
        q0, s0 = R._rotq_launch(x, 256)
        rq, rs = R.reference_rotq(x, 256)
        d = (q0.int() - rq.int()).abs()
        row["shipped_vs_eager_ref"] = {"max": int(d.max()), "n_diff": int((d > 0).sum()), "n": int(d.numel()),
                                       "scale_equal": bool(torch.equal(s0, rs))}
        row["shipped_ms"] = bench(lambda: R._rotq_launch(x, 256))
        row["norot_quant_ms"] = bench(lambda: R._rotq_launch(x, 0))
        for c in ROTQ_CFGS:
            key = "x".join(map(str, c))
            try:
                q, s = rotq_cfg_launch(x, *c, h)
                row["cfg"][key] = {"ms": bench(lambda: rotq_cfg_launch(x, *c, h)),
                                   "q_equal": bool(torch.equal(q, q0)), "s_equal": bool(torch.equal(s, s0))}
            except Exception as e:  # noqa: BLE001
                row["cfg"][key] = {"error": repr(e)[:300]}
        for c in KRON_CFGS:
            key = "x".join(map(str, c))
            try:
                q, s = kron_launch(x, *c, h16)
                dq = (q.int() - q0.int()).abs()
                dr = (q.int() - rq.int()).abs()
                row["kron"][key] = {"ms": bench(lambda: kron_launch(x, *c, h16)),
                                    "q_equal": bool(torch.equal(q, q0)), "s_equal": bool(torch.equal(s, s0)),
                                    "vs_shipped_max": int(dq.max()), "vs_shipped_n_diff": int((dq > 0).sum()),
                                    "vs_eager_n_diff": int((dr > 0).sum()),
                                    "s_rel_max": float(((s - s0).abs() / s0).max())}
            except Exception as e:  # noqa: BLE001
                row["kron"][key] = {"error": repr(e)[:600]}
        del x
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        row["error"] = traceback.format_exc()[-1500:]
    res["rotq"].append(row)
    dump()

EXTRA_TILES = [(128, 128, 64, 8, 8, 2), (64, 64, 128, 8, 4, 2), (128, 256, 64, 8, 8, 2), (64, 128, 128, 8, 8, 2),
               (128, 64, 128, 8, 8, 2), (64, 64, 64, 8, 4, 2)]


def wquant(w):
    ws = (w.float().abs().amax(1).clamp(min = 1e-12) / 127.0)
    wq = torch.round(w.float() / ws[:, None]).clamp(-127, 127).to(torch.int8)
    return wq.contiguous(), ws.contiguous()


for fam, m, n, k in GEMMS:
    row = {"family": fam, "M": m, "N": n, "K": k, "tiles": {}}
    try:
        torch.manual_seed(1)
        x = torch.randn(m, k, device = dev, dtype = torch.bfloat16)
        w = torch.randn(n, k, device = dev, dtype = torch.bfloat16) * 0.02
        row["bf16_ms"] = bench(lambda: F.linear(x, w))
        wq, ws = wquant(w)
        h = build_convrot_hadamard(256, device = dev, dtype = torch.bfloat16)
        # weight-only int8 as the native Linear runs it eagerly: rotate x, widen + scale the codes, bf16 GEMM
        row["wo_rotate_ms"] = bench(lambda: (x.reshape(m, k // 256, 256) @ h).reshape(m, k))
        row["wo_dequant_ms"] = bench(lambda: (wq.to(torch.float32) * ws[:, None]).to(torch.bfloat16))
        row["wo_total_ms"] = bench(lambda: F.linear((x.reshape(m, k // 256, 256) @ h).reshape(m, k),
                                                    (wq.to(torch.float32) * ws[:, None]).to(torch.bfloat16)))
        xq, xs = R._rotq_launch(x, 256)
        out = torch.empty((m, n), device = dev, dtype = torch.bfloat16)
        default = R._mm_cfg(m, k)
        row["default_tile"] = list(default)
        R._launch_tile(default, xq, xs, wq, ws, None, out, m, n, k)
        ref = out.clone()
        for t in [default] + list(race.RACE_TILES) + EXTRA_TILES:
            key = "x".join(map(str, t))
            if key in row["tiles"]:
                continue
            try:
                o2 = torch.empty_like(out)
                R._launch_tile(t, xq, xs, wq, ws, None, o2, m, n, k)
                row["tiles"][key] = {"ms": bench(lambda: R._launch_tile(t, xq, xs, wq, ws, None, o2, m, n, k)),
                                     "equal": bool(torch.equal(bits(o2), bits(ref)))}
            except Exception as e:  # noqa: BLE001
                row["tiles"][key] = {"error": repr(e)[:300]}
        row["rotq_ms"] = bench(lambda: R._rotq_launch(x, 256))
        del x, w, wq, ws, xq, xs, out, ref
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        row["error"] = traceback.format_exc()[-1500:]
    res["gemm"].append(row)
    dump()
res["done"] = True
dump()
