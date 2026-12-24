"""LTX-2.5 GGUF layers on a Radeon card through Studio's own GGUF forward: 16-bit as on main against INT8 designs.

Run from studio/backend of the patched tree: python gguf_int8_bench.py --out FILE [--pick FILE] [--force-arch] [--cpu-dry-run]
1. parts: how long the packed weight -> INT8 step and the input -> INT8 step take, per format and per design (checked in fp64).
2. layers: whole forwards. bf16 = main; int8 = the patch; the other arms change one design each. bf16 runs again last: the noise.
A design is a snippet run inside diffusion_gguf_rotq_triton, so the clip run can append the same text to that file.
"err" is the distance to the fp32 product of the unpacked weight. Last line: GATE PASS / FAIL and the design picked."""
import argparse, json, sys, time, types
sys.path.insert(0, ".")
import torch
ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True); ap.add_argument("--pick"); ap.add_argument("--reps", type = int, default = 15); ap.add_argument("--force-arch", action = "store_true"); ap.add_argument("--cpu-dry-run", action = "store_true")
a = ap.parse_args()
import os
if a.force_arch: os.environ["UNSLOTH_DIFFUSION_GGUF_W8A8"] = "1"
import gguf
from diffusers.quantizers.gguf import utils as gu
from core.inference import diffusion_gguf_compile as gc, diffusion_gguf_exact as ex, diffusion_native_w8a8_rdna as rdna
from core.inference import diffusion_gguf_rotq_triton as rq, diffusion_gguf_w8a8 as w8, rocm_bf16
dry = a.cpu_dry_run; T0 = time.perf_counter()
dev = torch.device("cpu") if dry else torch.device("cuda", 0)
sink = open(a.out, "a", encoding = "utf-8")
def P(**k): line = json.dumps(k); print("R", line, flush = True); sink.write(line + "\n"); sink.flush()
def sync():
    if not dry: torch.cuda.synchronize()
def ms(fn, reps = None):
    got = []
    with torch.inference_mode():
        for _ in range(3): fn()
        for _ in range(reps or a.reps): sync(); t = time.perf_counter(); fn(); sync(); got.append((time.perf_counter() - t) * 1e3)
    return round(sorted(got)[len(got) // 2], 3)
ex.install_exact_dequant()
if dry: gc.apply_patch = lambda t, n, f, **k: setattr(t, n, f) or True      # no unsloth_zoo on the dry-run host
print("compiled dequant:", gc.install_compiled_dequant(), "forward patched:", gc.is_forward_patched(), flush = True)
if not gc.is_forward_patched(): print("GATE VOID: Studio's GGUF forward is not in place (is unsloth_zoo installed?)", gc._compile_error); sys.exit(2)
FMT = list(rq._FORMATS); SHAPES = [("attn1.to_q", "Q4_K", 4096, 4096), ("attn1.to_k", "Q6_K", 4096, 4096), ("ff.net.0.proj", "Q5_K", 16384, 4096), ("ff.net.2", "Q5_K", 4096, 16384)]
ROWS = (3520, 14080)
if dry: SHAPES, ROWS, a.reps = [("attn1.to_q", "Q4_K", 512, 512), ("ff.net.0.proj", "Q5_K", 1024, 512)], (300,), 1
QT = gguf.GGMLQuantizationType
def packed(kind, n, k): raw = rq._check_input(kind, k, dev)[0]; return raw.repeat(-(-n // raw.shape[0]), 1)[:n].clone()
dit = torch.nn.Module(); block = torch.nn.Module(); dit.transformer_blocks = torch.nn.ModuleList([block]); layers = {}
def add(path, kind, n, k):
    lin = gu.GGUFLinear(k, n, bias = True, compute_dtype = torch.bfloat16)
    lin.weight = gu.GGUFParameter(packed(kind, n, k), quant_type = getattr(QT, kind)); lin.bias = torch.nn.Parameter(torch.randn(n, device = dev, dtype = torch.bfloat16), requires_grad = False)
    parent = block; *up, leaf = path.split(".")
    for p in up:
        if not hasattr(parent, p): parent.add_module(p, torch.nn.Module())
        parent = getattr(parent, p)
    parent.add_module(leaf, lin); return lin
for name, kind, n, k in SHAPES: layers[name] = add(name, kind, n, k)
KS = sorted({k for *_, k in SHAPES})
for i, f in enumerate(FMT):
    for k in KS: add(f"x{i}_{k}.net.0.proj", f, 1024 if k == KS[0] else 4096, k)      # every format, so that install checks each converter
log = types.SimpleNamespace(info = lambda m, *x: print(m % x, flush = True), warning = lambda m, *x: print("WARNING", m % x, flush = True))
t = time.perf_counter()
if dry:
    rocm_bf16.is_rocm_torch = rq.is_rocm_torch = lambda _t: True
    rdna._STATE.update(on = {None: True}, rotq = rdna.reference_rotq, mm = rdna.reference_mm_stock)
    marked = w8.mark(dit, "ltx-2.5")
    def fake(raw, fmt, nbytes, k):
        name = next((f for f, v in rq._FORMATS.items() if v == (fmt, nbytes)), None); ts = None if name is None else gguf.GGML_QUANT_SIZES[getattr(QT, name)][1]
        v = raw if name is None else ex._FUNCTIONS[name](raw.reshape(-1, ts), None, ts, torch.float32).reshape(raw.shape[0], k); q, s = rdna.reference_rotq(v.float(), 256); return q, s.view(-1)
    rq._launch = fake; rq._READY[None] = frozenset((f, k) for f in (*FMT, "bf16") for k in KS)
else:
    target = types.SimpleNamespace(device = "cuda", backend = "rocm", dtype = torch.bfloat16, torch_device = "cuda:0")
    marked = w8.install(dit, types.SimpleNamespace(name = "ltx-2.5"), target, logger = log)
ready = dict(rq._READY); total = len(w8._marked(dit)) if marked else 0
P(kind = "setup", card = "cpu" if dry else torch.cuda.get_device_name(0), arch = "" if dry else rocm_bf16._device_gfx_arch(torch, 0), torch = torch.__version__, triton = rdna._triton_version(), checks_s = round(time.perf_counter() - t, 1), marked = marked, passed = sorted(map(str, next(iter(ready.values()), ()))), broken = rdna._STATE.get("broken"))
if not marked: print("GATE VOID: the INT8 route did not engage"); sys.exit(2)
BASE = {k: rq.__dict__[k] for k in ("_TILES", "convert", "convert_rows", "dense_rows")}; FAST0 = rdna._ROTQ_FAST_ARCHS
def design(text):
    rq.__dict__.update(BASE); rdna._ROTQ_FAST_ARCHS = FAST0; rdna._ROTQ_FAST_OFF.clear(); rdna._STATE["broken"] = None
    rq._READY.clear(); rq._READY.update(ready); exec(text, rq.__dict__)
FAST = "from . import diffusion_native_w8a8_rdna as _r; _r._ROTQ_FAST_ARCHS = frozenset({'gfx1151', 'gfx1200', 'gfx1201'}); convert_rows = dense_rows"
DESIGNS = {"int8": "", "input_rdna": "convert_rows = dense_rows", "input_rdna_packed": FAST, "unpack_first": "convert = lambda raw, q: None", "unpack_first_rdna": "convert = lambda raw, q: None; convert_rows = dense_rows"}
# --- 1. parts
TILES = [(16, 8), (16, 4), (32, 8), (32, 4), (64, 8), (8, 4), (128, 8)]; best = {}
index = next(iter(ready))
for k in KS:
    chunk_n = 4096; row = {}
    for held, warps in (TILES if not dry else TILES[:2]):
        design(f"_TILES = ((128, {held}, {warps}),)"); tot = 0.0; one = {}
        for f in (("bf16", *FMT) if (held, warps) == (16, 8) else ("bf16", "Q4_K", "Q5_K")):
            if (f, k) not in ready[index]: one[f] = "check failed"; continue
            raw = torch.randn(14080, k, device = dev, dtype = torch.bfloat16) if f == "bf16" else packed(f, chunk_n, k); fmt, nb = (0, 512) if f == "bf16" else rq._FORMATS[f]
            try:
                if not dry and not rq._matches(f, k, dev): one[f] = "wrong"; continue
                one[f] = ms(lambda: rq._launch(raw, fmt, nb, k), 7)
            except Exception as e: one[f] = repr(e)[:80]
        row[(held, warps)] = one; P(kind = "tile", k = k, held = held, warps = warps, rows_bf16 = 14080, rows_packed = chunk_n, ms = one, t = round(time.perf_counter() - T0))
    score = {c: sum(o[f] if isinstance(o[f], float) else 1e6 for f in ("bf16", "Q4_K", "Q5_K") if f in o) for c, o in row.items()}; best[k] = min(score, key = score.get); P(kind = "tile_best", k = k, tile = best[k], against_today = round(score[(16, 8)] / score[best[k]], 3))
    x = torch.randn(14080, k, device = dev, dtype = torch.bfloat16); design("")
    p = {"rotq_rdna": ms(lambda: rdna.rotq(x, 256), 7)}; design(FAST)
    try: p["rotq_rdna_packed"] = ms(lambda: rdna.rotq(x, 256), 7)
    except Exception as e: p["rotq_rdna_packed"] = repr(e)[:80]
    raw = packed("Q5_K", chunk_n, k); ts = rq._FORMATS["Q5_K"][1]; dense = ex._FUNCTIONS["Q5_K"]; design("")
    lin = gu.GGUFLinear(k, chunk_n, bias = False, compute_dtype = torch.bfloat16); lin.weight = gu.GGUFParameter(raw, quant_type = QT.Q5_K); xs = torch.randn(1, k, device = dev, dtype = torch.bfloat16)
    p["unpack_q5"] = ms(lambda: lin(xs), 7)      # one row: nearly only the unpacking to 16-bit
    P(kind = "part", k = k, ms = p); del x, raw, lin
if len(best) == 2 and any(best[k] != (16, 8) for k in KS): a_, b_ = (best[k] for k in KS); DESIGNS["tile_best"] = f"_TILES = ((16, {a_[0]}, {a_[1]}), (128, {b_[0]}, {b_[1]}))"
if "tile_best" in DESIGNS: DESIGNS["tile_best_input_rdna"] = DESIGNS["tile_best"] + "; convert_rows = dense_rows"; DESIGNS["tile_best_input_rdna_packed"] = DESIGNS["tile_best"] + "; " + FAST
# --- 2. layers
res = {}
for name, kind, n, k in SHAPES:
    lin = layers[name]; ts = gguf.GGML_QUANT_SIZES[getattr(QT, kind)][1]
    dense = ex._FUNCTIONS[kind](lin.weight.as_tensor().reshape(-1, ts), None, ts, torch.float32).reshape(n, k)
    for m in ROWS:
        x = torch.randn(1, m, k, device = dev, dtype = torch.bfloat16); ref = x[0, :256].float() @ dense.T + lin.bias.float()
        for i, which in enumerate(("bf16", *DESIGNS, "bf16")):
            design(DESIGNS.get(which, "")); setattr(lin, w8._MARK, 0 if which == "bf16" else 256); calls = w8.call_count()
            try: t = ms(lambda: lin(x)); out = lin(x)
            except Exception as e: P(kind = "layer", layer = name, rows = m, arm = which, error = repr(e)[:200]); continue
            assert (w8.call_count() > calls) == (which != "bf16"), "the arm did not engage"
            err = round(float((out[0, :256].float() - ref).norm() / ref.norm()), 5); P(kind = "layer", layer = name, fmt = kind, n = n, k = k, rows = m, arm = which + ("_again" if i > 0 and which == "bf16" else ""), ms = t, err = err, broken = rdna._STATE.get("broken")); res.setdefault(which, {}).setdefault((name, m), []).append((t, err))
    del dense
g = torch.randn(14080, 16384 if not dry else 64, device = dev, dtype = torch.bfloat16); P(kind = "part", gelu_ms = ms(lambda: torch.nn.functional.gelu(g, approximate = "tanh"), 7))
ok = {}
for w in DESIGNS:
    r = {str(q): (min(v[0] for v in res["bf16"][q]) / res[w][q][0][0], res[w][q][0][1]) for q in res["bf16"] if q in res.get(w, {})}; big = [v for q, v in r.items() if str(max(ROWS)) in q]
    if len(r) < len(res["bf16"]): continue
    ok[w] = (all(x >= 1.3 and e <= 0.02 for x, e in big), sum(res[w][q][0][0] for q in res["bf16"])); P(kind = "design", arm = w, slowest_layer_gain = round(min(x for x, _ in big), 3), worst_err = max(e for _, e in r.values()), sum_ms = round(ok[w][1], 2), passes = ok[w][0])
good = [w for w in ok if ok[w][0]]; pick = min(good, key = lambda w: ok[w][1]) if good else None
if pick and pick != "int8" and ok["int8"][0] and ok["int8"][1] <= ok[pick][1] * 1.03: pick = "int8"      # within 3%: no extra code
if a.pick: open(a.pick, "w").write(DESIGNS[pick] if pick else "NONE")
print(f"GATE {'PASS' if pick else 'FAIL'} int8={'pass' if ok.get('int8', (0,))[0] else 'fail'} pick={pick} text={DESIGNS.get(pick)!r} peak_mib={0 if dry else torch.cuda.max_memory_allocated() >> 20} s={time.perf_counter() - T0:.0f}", flush = True)
