"""The MiniMax-H3 video decoder alone: where the time of one decode goes and what makes it shorter. Two public clips are encoded with the real
VAE, their latents are decoded again. argv: BACKEND_DIR OUT_JSON MINUTES. R27M_TINY=1: a small random decoder on the CPU (rehearsal)."""
import contextlib, gc, json, logging, os, statistics, subprocess, sys, time, traceback
from pathlib import Path
T0 = time.time(); BACKEND, OUT, LIMIT = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]) * 60
TINY = os.environ.get("R27M_TINY") == "1"; sys.path.insert(0, BACKEND); logging.basicConfig(level = logging.INFO)
import numpy as np, torch, torch.nn.functional as F
R = {"versions": {"torch": torch.__version__, "hip": torch.version.hip}, "t": {}, "micro": {}, "chunk": {}, "split": {}, "full": {}, "errors": {}, "notes": []}
OUT.parent.mkdir(parents = True, exist_ok = True)
def save(): R["t"]["total"] = round(time.time() - T0, 1); OUT.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
def left(): return LIMIT - (time.time() - T0)
def say(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush = True)
cuda = torch.cuda.is_available(); dev = torch.device("cuda", 0) if cuda else torch.device("cpu")
sync = torch.cuda.synchronize if cuda else (lambda: None)
@contextlib.contextmanager
def part(name):
    t = time.time(); say("start", name)
    try: yield
    except Exception as e:  # noqa: BLE001 - the other parts still count
        R["errors"][name] = f"{type(e).__name__}: {e}"[:600]; say("ERROR", name, traceback.format_exc()[-1500:])
        if cuda: torch.cuda.empty_cache()
    R["t"][name] = round(time.time() - t, 1); save()
from core.inference import video_minimax_h3_vae as H, diffusion_native_w8a8_rdna as RD
from core.inference.diffusion_convrot import build_convrot_hadamard
log = logging.getLogger("r27m"); torch.set_grad_enabled(False)

# ---- the VAE as Studio loads it: hosted 16-bit file, decoder in bf16, padded weights on the card, Studio's own speed levers
def load(dtype):
    if TINY:
        from diffusers import AutoencoderKLMiniMaxH3
        torch.manual_seed(0); v = AutoencoderKLMiniMaxH3(block_out_channels = (8, 8, 16, 16, 16, 16), layers_per_block = 1, norm_num_groups = 4, decoder_num_layers = 4, decoder_num_attention_heads = 4, decoder_attention_head_dim = 64)
        pin = set(type(v)._keep_in_fp32_modules)
        for n, p in v.named_parameters():
            if not pin.intersection(n.split(".")): p.data = p.data.to(dtype)
        v = v.eval(); H._install_decoder(v); H._install_tile_batch(v); return v
    from huggingface_hub import hf_hub_download
    from core.inference.video_minimax_h3 import H3_COMPONENT_REPO, H3_VIDEO_VAE
    from core.inference.video_minimax_h3_vae_hosted import load_h3_hosted_vae
    cfg = json.load(open(hf_hub_download("MiniMaxAI/MiniMax-H3", "vae/config.json", token = False))); v = load_h3_hosted_vae(hf_hub_download(H3_COMPONENT_REPO, H3_VIDEO_VAE, token = False), cfg, dtype, logger = log)
    n = H.place_rocm_decoder_pitch(v, dev, speed_mode = "default", logger = log); v = v.to(dev); v.enable_tiling()
    R["notes"].append({"dtype": str(dtype), "padded weights": n, "levers": H.apply_h3_vae_speedups(v, speed_mode = "default", logger = log)}); return v

# ---- clips
MEAN, STD = (torch.tensor(x).view(1, 3, 1, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
FR, HH, WW = (22, 256, 320) if TINY else (124, 480, 864)
def clip(repo, name, kind):
    import av
    if TINY: return torch.from_numpy(np.random.default_rng(1).integers(0, 255, (FR, HH, WW, 3), dtype = np.uint8))
    from huggingface_hub import hf_hub_download
    out = []
    with av.open(hf_hub_download(repo, name, repo_type = kind, token = False)) as c:
        for f in c.decode(video = 0):
            h = round(f.height * WW / f.width / 2) * 2; a = f.reformat(WW, h, "rgb24", interpolation = "AREA").to_ndarray(); y = (h - HH) // 2; out.append(a[y : y + HH])
            if len(out) == FR: break
    return torch.from_numpy(np.stack(out))
def u8(v): return ((v[0].float() * STD[0].to(v.device) + MEAN[0].to(v.device)).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 3, 0).cpu()

# ---- the block stack with switches; no switch set = Studio's own function
O, CODES, SPLIT = {}, {}, {}
stock_stack = H._fast_block_stack
def codes(src, first):
    had = build_convrot_hadamard(256, device = dev, dtype = torch.float32)
    for i, b in enumerate(src.transformer_blocks):
        if i < first or i in CODES: continue
        CODES[i] = {}
        for n, m in (("q", b.attn.to_q), ("k", b.attn.to_k), ("v", b.attn.to_v), ("o", b.attn.to_out[0]), ("p", b.ff.net[0].proj), ("d", b.ff.net[2])):
            wq, ws = H._quantize_int8_weight(m.weight.data.float(), had); CODES[i][n] = (wq.contiguous(), ws.view(torch.float32).contiguous())
# Studio's three small kernels with the bias of the multiply before them added inside: no second pass over its output
def rope_b(x, c, s_, heads, eps, b): 
    if b is None or not KB: return H._qk_norm_rope_(x if b is None else x.add_(b), c, s_, heads, eps)
    d = x.shape[-1] // heads; n = x.numel() // d; KB["rope"][((n + 31) // 32,)](x, b, c, s_, n, heads, c.stride(-2), float(eps), HEAD_D = d, ROT = c.shape[-1], BLOCK = 32, num_warps = 4, enable_fp_fusion = False)
def swiglu_b(x, b):
    if b is None or not KB: return H._swiglu(x if b is None else x + b)
    n = x.shape[-1] // 2; o = torch.empty((*x.shape[:-1], n), dtype = x.dtype, device = x.device); KB["swiglu"][(x.numel() // x.shape[-1], (n + 2047) // 2048)](x, b, o, n, BLOCK_N = 2048, num_warps = 4); return o
def norm_b(h, o, b, scale, norm, dt):
    if b is None or not KB: return H._add_rmsnorm(h, o if b is None else o + b, scale, norm, dt)
    n = h.shape[-1]; h2 = h.view(-1, n); y = torch.empty(h2.shape, dtype = dt, device = h.device); KB["norm"][(h2.shape[0],)](h2, o, b, scale, norm.weight, y, n, float(norm.eps), BLOCK_N = H._next_pow2(n), num_warps = 8, enable_fp_fusion = False); return y.view(h.shape)
KB = {}
def kernels_b():
    import triton, triton.language as tl
    globals().update(triton = triton, tl = tl)
    @triton.jit
    def norm(h_ptr, o_ptr, b_ptr, s_ptr, w_ptr, n_ptr, N, eps, BLOCK_N: tl.constexpr):
        row = tl.program_id(0).to(tl.int64); cols = tl.arange(0, BLOCK_N); mask = cols < N
        h = tl.load(h_ptr + row * N + cols, mask = mask, other = 0.0).to(tl.float32)
        o = tl.load(o_ptr + row * N + cols, mask = mask, other = 0.0).to(tl.float32) + tl.load(b_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
        h = h + o * tl.load(s_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
        tl.store(h_ptr + row * N + cols, h.to(h_ptr.dtype.element_ty), mask = mask)
        ms = tl.sum(h * h, axis = 0) / N
        tl.store(n_ptr + row * N + cols, (h * (1.0 / tl.sqrt(ms + eps)) * tl.load(w_ptr + cols, mask = mask, other = 0.0).to(tl.float32)).to(n_ptr.dtype.element_ty), mask = mask)
    @triton.jit
    def rope(x_ptr, b_ptr, cos_ptr, sin_ptr, n_head_rows, heads, cs_stride, eps, HEAD_D: tl.constexpr, ROT: tl.constexpr, BLOCK: tl.constexpr):
        hr = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK); rmask = hr < n_head_rows; d = tl.arange(0, HEAD_D); half = ROT // 2
        partner = tl.where(d < half, d + half, tl.where(d < ROT, d - half, d)); base = hr[:, None] * HEAD_D; bb0 = (hr % heads)[:, None] * HEAD_D
        x = tl.load(x_ptr + base + d[None, :], mask = rmask[:, None], other = 0.0).to(tl.float32) + tl.load(b_ptr + bb0 + d[None, :]).to(tl.float32)
        xp = tl.load(x_ptr + base + partner[None, :], mask = rmask[:, None], other = 0.0).to(tl.float32) + tl.load(b_ptr + bb0 + partner[None, :]).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis = 1) / HEAD_D + eps); dt = x_ptr.dtype.element_ty
        xn = (x * rstd[:, None]).to(dt).to(tl.float32); xpn = (xp * rstd[:, None]).to(dt).to(tl.float32); rot = d < ROT
        off = (hr // heads)[:, None] * cs_stride + tl.where(rot, d, 0)[None, :]; m = rmask[:, None] & rot[None, :]
        cos = tl.load(cos_ptr + off, mask = m, other = 1.0).to(tl.float32); sin = tl.load(sin_ptr + off, mask = m, other = 0.0).to(tl.float32)
        a = (xn * cos).to(dt).to(tl.float32); b = (tl.where((d < half)[None, :], -xpn, xpn) * sin).to(dt).to(tl.float32)
        tl.store(x_ptr + base + d[None, :], tl.where(rot[None, :], a + b, xn).to(dt), mask = rmask[:, None])
    @triton.jit
    def swiglu(x_ptr, b_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
        row = tl.program_id(0).to(tl.int64); cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N); mask = cols < N; dt = out_ptr.dtype.element_ty
        hid = tl.load(x_ptr + row * 2 * N + cols, mask = mask, other = 0.0).to(tl.float32) + tl.load(b_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
        gate = tl.load(x_ptr + row * 2 * N + N + cols, mask = mask, other = 0.0).to(tl.float32) + tl.load(b_ptr + N + cols, mask = mask, other = 0.0).to(tl.float32)
        tl.store(out_ptr + row * N + cols, (hid * (gate / (1.0 + tl.exp(-gate))).to(dt).to(tl.float32)).to(dt), mask = mask)
    KB.update(norm = norm, rope = rope, swiglu = swiglu)
if cuda: kernels_b()
class tick:
    def __init__(s, n): s.n = n
    def __enter__(s):
        if O.get("split"): sync(); s.t = time.perf_counter()
    def __exit__(s, *a):
        if O.get("split"): sync(); SPLIT[s.n] = SPLIT.get(s.n, 0.0) + time.perf_counter() - s.t
def stack(decoder, hs, cos, sin, dt):
    if not O: return stock_stack(decoder, hs, cos, sin, dt)
    bl = decoder.transformer_blocks; B, S, D = hs.shape; h = hs.to(H._residual_dtype(hs, bl)).contiguous(); q8, a8 = O.get("int8", 999), O.get("attn8", 999)
    with tick("norm"): x = H._add_rmsnorm(h, None, None, bl[0].norm1, dt)
    c2, s2 = cos.reshape(-1, cos.shape[-1]), sin.reshape(-1, sin.shape[-1])
    for i, b in enumerate(bl):
        a, w = b.attn, CODES.get(i) if i >= q8 else None
        def lin(n, m, x, q = None):
            if w is None: return F.linear(x, m.weight) if O.get("bias") else m(x)
            q = q or RD.rotq(x, 256); R["int8_calls"] = R.get("int8_calls", 0) + 1
            return RD.w8a8_mm(q[0], q[1], *w[n], m.bias, dt)
        bi = (lambda m: m.bias) if O.get("bias") and w is None else (lambda m: None)
        with tick("mul_qkv"):
            q0 = RD.rotq(x, 256) if w is not None else None; q, k, v = lin("q", a.to_q, x, q0), lin("k", a.to_k, x, q0), lin("v", a.to_v, x, q0)
        with tick("rope"): rope_b(q, c2, s2, a.heads, a.norm_q.eps, bi(a.to_q)); rope_b(k, c2, s2, a.heads, a.norm_k.eps, bi(a.to_k)); v = v if bi(a.to_v) is None else v.add_(a.to_v.bias)
        q, k, v = (t.view(B, S, a.heads, -1) for t in (q, k, v))
        with tick("attention"):
            if i >= a8:
                from core.inference.diffusion_int8_attention import int8_attention_impl
                o = int8_attention_impl(q, k, v)
            elif O.get("contig"): o = F.scaled_dot_product_attention(*(t.permute(0, 2, 1, 3).contiguous() for t in (q, k, v))).permute(0, 2, 1, 3)
            else: o = F.scaled_dot_product_attention(*(t.permute(0, 2, 1, 3) for t in (q, k, v))).permute(0, 2, 1, 3)
            o = o.reshape(B, S, D)
        with tick("mul_out"): o = lin("o", a.to_out[0], o)
        with tick("norm"): x = norm_b(h, o, bi(a.to_out[0]), b.scale1, b.norm2, dt)
        with tick("mul_ff_up"): o = lin("p", b.ff.net[0].proj, x)
        with tick("swiglu"): o = swiglu_b(o, bi(b.ff.net[0].proj))
        with tick("mul_ff_down"): o = lin("d", b.ff.net[2], o)
        with tick("norm"):
            if i + 1 < len(bl): x = norm_b(h, o, bi(b.ff.net[2]), b.scale2, bl[i + 1].norm1, dt)
            else: h.add_((o if bi(b.ff.net[2]) is None else o + b.ff.net[2].bias) * b.scale2)
    return h
H._fast_block_stack = stack

state = {"tuned": False}
@contextlib.contextmanager
def arm(a, vae):
    """a: {"int8": first block, "attn8": first block, "batch": tiles, "w"/"h": least overlap, "tuned", "flat": weights without padding}"""
    O.clear(); O.update({k: a[k] for k in ("int8", "attn8", "split", "own", "bias", "contig") if k in a}); os.environ.pop(H.H3_VAE_TILE_BATCH_ENV, None)
    if a.get("batch"): os.environ[H.H3_VAE_TILE_BATCH_ENV] = str(a["batch"])
    ov = vae.tile_sample_min_overlap_width, vae.tile_sample_min_overlap_height; vae.tile_sample_min_overlap_width, vae.tile_sample_min_overlap_height = a.get("w", ov[0]), a.get("h", ov[1])
    ls = [m for m in vae.decoder.modules() if type(m) is torch.nn.Linear] if a.get("flat") else []; old = [m.weight.data for m in ls]
    if ls:
        for m in ls:
            if not hasattr(m, "_flat"): m._flat = m.weight.data.clone(memory_format = torch.contiguous_format)
            m.weight.data = m._flat
    if a.get("tuned"): torch.cuda.tunable.enable(True)
    try: yield
    finally:
        if a.get("tuned"): torch.cuda.tunable.enable(False)
        for m, w in zip(ls, old): m.weight.data = w
        O.clear(); os.environ.pop(H.H3_VAE_TILE_BATCH_ENV, None); vae.tile_sample_min_overlap_width, vae.tile_sample_min_overlap_height = ov
def timed(f):
    sync(); t = time.perf_counter(); o = f(); l = time.perf_counter() - t; sync(); return o, l, time.perf_counter() - t

with part("load bf16"): vae = load(torch.bfloat16)
with part("load fp16"): vae16 = load(torch.float16)
CL = [("space", "MiniMaxAI/MiniMax-H3", "assets/t2va_2k.mp4", None), ("bunny", "hf-internal-testing/fixtures_videos", "Big_Buck_Bunny_720_10s_10MB.mp4", "dataset")]; SRC, LAT = {}, {}
for n, repo, f, kind in CL:
    with part("encode " + n):
        SRC[n] = clip(repo, f, kind); x = (SRC[n].permute(3, 0, 1, 2)[None].float().div(255) - MEAN) / STD
        if (P := OUT.parent / f"{n}.pt").exists(): LAT[n] = torch.load(P).to(dev); continue
        LAT[n] = vae.encode(x.to(dev), return_dict = False)[0].mode(); R["notes"].append({"latent " + n: list(LAT[n].shape), "std": float(LAT[n].float().std())}); torch.save(LAT[n].half().cpu(), P); del x
if cuda: torch.cuda.empty_cache()
with part("int8 build"):
    if cuda: R["rdna"] = RD.prepare(dev)
    if not RD.enabled_for(0): RD._STATE["rotq"], RD._STATE["mm"] = RD.reference_rotq, RD.reference_mm; R["notes"].append("INT8: reference maths, not the kernels")
    N = len(vae.decoder.transformer_blocks); HALF = N // 2; codes(vae16.decoder, 0)
with part("int8 maths"):
    m = vae.decoder.transformer_blocks[HALF].ff.net[0].proj; x = torch.randn(64, m.in_features, device = dev, dtype = torch.bfloat16); y = m(x).float(); q = RD.rotq(x, 256); z = RD.w8a8_mm(q[0], q[1], *CODES[HALF]["p"], m.bias, torch.bfloat16).float()
    R["int8 against 16 bit, relative"] = float((y - z).norm() / y.norm()); say(R["int8 against 16 bit, relative"])
with part("int8 attention check"):
    if cuda:
        from core.inference import diffusion_int8_attention as IA
        R["attn8"] = {k: v for k, v in IA.verdict(dev, torch.bfloat16, 32, 64, timed = False).items()}

# ---- one multiply at the decoder's own shapes
def rep(f, n):
    for _ in range(n): f()
MT = lambda f, n = 6: (rep(f, 1), [round(1e3 * timed(lambda: rep(f, n))[2] / n, 3) for _ in range(3)])[1]
b0 = vae.decoder.transformer_blocks[HALF]; S = 7 * 256 + 5; Dm = b0.attn.to_q.in_features; SH = {"qkvo": b0.attn.to_q, "ff_up": b0.ff.net[0].proj, "ff_down": b0.ff.net[2]}
with part("micro"):
    if cuda:
        for tiles in (4, 2, 1):
            for n, m in SH.items():
                K, NN = m.in_features, m.out_features; r = {}
                for dt in (torch.bfloat16,):
                    x = torch.randn(tiles, S, K, device = dev, dtype = dt); w = m.weight.data.to(dt).contiguous(); bias = m.bias.data.to(dt); pad = torch.empty(NN, K + 64, device = dev, dtype = dt)[:, :K]; pad.copy_(w); s = str(dt)[6:]
                    r[s + " flat"] = MT(lambda: F.linear(x, w, bias)); r[s + " padded"] = MT(lambda: F.linear(x, pad, bias))
                    r[s + " padded no bias"] = MT(lambda: F.linear(x, pad));
                wq, ws = CODES[HALF][{"qkvo": "q", "ff_up": "p", "ff_down": "d"}[n]]; x = x.bfloat16(); q = RD.rotq(x, 256); bias = bias.bfloat16()
                r["int8 rotate"] = MT(lambda: RD.rotq(x, 256)); r["int8 multiply"] = MT(lambda: RD.w8a8_mm(q[0], q[1], wq, ws, bias, torch.bfloat16)); R["micro"][f"{n} {tiles} tiles"] = r; say(n, tiles, r); save()
        from torch.nn.attention import SDPBackend as SB, sdpa_kernel
        for tiles in (4, 2, 1):
            q, k, v = (torch.randn(tiles, S, 32, 64, device = dev, dtype = torch.bfloat16) for _ in range(3)); p = [t.permute(0, 2, 1, 3) for t in (q, k, v)]; c = [t.contiguous() for t in p]
            r = {"default": MT(lambda: F.scaled_dot_product_attention(*p)), "default contiguous": MT(lambda: F.scaled_dot_product_attention(*c)), "int8": MT(lambda: IA.int8_attention_impl(q, k, v))}
            for b in ():
                try:
                    with sdpa_kernel(b): r[b.name] = MT(lambda: F.scaled_dot_product_attention(*p), 3)
                except Exception as e: r[b.name] = str(e)[:80]
            R["micro"][f"attention {tiles} tiles"] = r; say(tiles, r); save()
    del b0

# ---- one time-chunk of the clip (15 tiles), every arm in a mirrored order
Z = LAT["space"]; ch = lambda v: v._decode_clip(Z[:, :, 5:12].to(v.post_quant_conv.weight.dtype))
with part("split"):
    for n, a, v in (("bf16", {"split": 1}, vae), ("one bias", {"split": 1, "batch": 1, "bias": 1}, vae)):
        for k in range(2):
            SPLIT.clear()
            with arm(a, v): t = timed(lambda: ch(v))[2]
        R["split"][n] = {**{x: round(y, 3) for x, y in SPLIT.items()}, "all": round(t, 3), "outside the blocks": round(t - sum(SPLIT.values()), 3)}
    say(R["split"])
    with arm({}, vae): x = ch(vae)
    with arm({"own": 1}, vae): y = ch(vae)
    R["same as Studio's own blocks"] = bool(torch.equal(x, y)); del x, y
with part("tuning"):
    if cuda:
        tu = torch.cuda.tunable; f = str(OUT.parent / "tuned.csv"); os.environ["PYTORCH_TUNABLEOP_RESULTS_FILENAME"] = f; tu.set_max_tuning_duration(15); tu.set_max_tuning_iterations(4)
        for n in ("qkvo", "ff_down", "ff_up"):
            if left() < 0.6 * LIMIT: R["notes"].append(f"tuning of {n} left out, no time"); continue
            m = SH[n]; x = torch.randn(1, S, m.in_features, device = dev, dtype = torch.bfloat16); w = m.weight.data.contiguous(); t = time.time()
            tu.enable(True); tu.tuning_enable(True); F.linear(x, w, m.bias); tu.tuning_enable(False)
            R["micro"][f"{n} 1 tiles"]["bfloat16 flat tuned"] = MT(lambda: F.linear(x, w, m.bias)); tu.enable(False); state["tuned"] = True; say("tuned", n, round(time.time() - t), R["micro"][f"{n} 1 tiles"])
        R["tuned"] = [str(r) for r in tu.get_results()]
ARMS = {"base": ({}, 0), "one": ({"batch": 1}, 0), "one contig": ({"batch": 1, "contig": 1}, 0), "one bias": ({"batch": 1, "bias": 1}, 0), "one bias contig": ({"batch": 1, "bias": 1, "contig": 1}, 0), "four bias": ({"bias": 1}, 0),
        "one int8 half": ({"batch": 1, "int8": HALF}, 0), "one int8 all": ({"batch": 1, "int8": 0}, 0), "one attn8 half": ({"batch": 1, "attn8": HALF, "bias": 1}, 0), "one attn8 all": ({"batch": 1, "attn8": 0, "bias": 1}, 0), "one int8 half attn8 half": ({"batch": 1, "int8": HALF, "attn8": HALF, "bias": 1}, 0),
        "one int8 half attn8 all": ({"batch": 1, "int8": HALF, "attn8": 0, "bias": 1}, 0), "one int8 all attn8 all": ({"batch": 1, "int8": 0, "attn8": 0}, 0), "one w48 h32": ({"batch": 1, "w": 48, "h": 32}, 0)}
if state["tuned"]: ARMS["one tuned flat"] = ({"batch": 1, "flat": 1, "tuned": 1}, 0)
if TINY:
    for a, _ in ARMS.values(): a.pop("attn8", None)
with part("chunk"):
    for r in range(4):
        if r > 1 and left() < 0.42 * LIMIT: break
        for n in (list(ARMS) if r % 2 else list(ARMS)[::-1]):
            a, w = ARMS[n]; v = vae16 if w else vae
            try:
                with arm(a, v): o, l, t = timed(lambda: ch(v))
                del o
                if r: R["chunk"].setdefault(n, []).append(round(t, 3)); R.setdefault("chunk_launch", {}).setdefault(n, []).append(round(l, 3))
            except Exception as e: R["errors"]["chunk " + n] = f"{type(e).__name__}: {e}"[:400]; torch.cuda.empty_cache() if cuda else None
        say("round", r, {k: v[-1] for k, v in R["chunk"].items()}); save()
    if cuda: R["race"] = RD.race_report(); R["attn8 calls"] = dict(IA.STATS)
for v in (vae, vae16):
    for m in v.decoder.modules():
        if hasattr(m, "_flat") and not state["tuned"]: del m._flat
if cuda: torch.cuda.empty_cache()

# ---- LPIPS
LP = None
with part("lpips"):
    if not TINY:
        d = str(OUT.parent / "lp")
        for c in (["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--target", d, "lpips"], [sys.executable, "-m", "pip", "install", "--no-deps", "--target", d, "lpips"]):
            try: ok = subprocess.run(c, capture_output = True, text = True, timeout = 120); 
            except Exception as e: R["notes"].append(str(e)[:200]); continue
            if ok.returncode == 0: break
            R["notes"].append(ok.stderr[-300:])
        sys.path.append(d); import lpips; LP = lpips.LPIPS(net = "alex", verbose = False).to(dev).eval()
def against(a, b):
    d = (a.to(dev).to(torch.int16) - b.to(dev).to(torch.int16)).abs(); mse = (d.float() ** 2).mean((1, 2, 3)); r = {"psnr": round(float((10 * torch.log10(255 ** 2 / mse.clamp(min = 1e-9))).mean()), 3), "mean": round(float(d.float().mean()), 4), "max": int(d.max()), "over 8 %": round(100 * float((d.amax(-1) > 8).float().mean()), 3)}
    if LP is not None:
        i = torch.arange(0, a.shape[0], 4); p = lambda t: t[i].to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1; x, y = p(a), p(b); l = torch.cat([LP(x[j : j + 4], y[j : j + 4]).flatten() for j in range(0, len(i), 4)]); r["lpips"] = round(float(l.mean()), 5); r["lpips worst"] = round(float(l.max()), 5)
    return r

# ---- whole decodes
FULL = [(c, a) for a in ("base", "one", "one bias", "one int8 half attn8 half", "one int8 half attn8 all", "one int8 all attn8 all", "one w48 h32", "one bias contig", "one tuned flat") for c in ("space", "bunny") if a in ARMS]
ref = {}; pics = OUT.parent / "pics"; pics.mkdir(exist_ok = True); last = 70
for n, name in FULL:
    if left() < 1.15 * last + 15: R["notes"].append(f"whole decode left out, no time: {n} {name}"); continue
    if n not in LAT: continue
    with part(f"full {n} {name}"):
        a, w = ARMS[name.replace(" again", "")]; v = vae16 if w else vae; t1 = time.time()
        if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        c0 = R.get("int8_calls", 0); m0 = torch.cuda.memory_allocated() if cuda else 0
        with arm(a, v): o, l, t = timed(lambda: v.decode(LAT[n], return_dict = False)[0])
        pk = (torch.cuda.max_memory_allocated() - m0) / 2**30 if cuda else 0; f, _, tc = timed(lambda: u8(o)); fin = bool(torch.isfinite(o).all()); del o
        r = {"s": round(t, 2), "launched after s": round(l, 2), "to 8 bit and RAM s": round(tc, 2), "peak above the weights GiB": round(pk, 2), "finite": fin, "int8 calls": R.get("int8_calls", 0) - c0, "to source": against(f, SRC[n][: len(f)])}
        if name == "base": ref[n] = f
        elif n in ref: r["to base"] = against(f, ref[n])
        R["full"].setdefault(n, {})[name] = r; last = time.time() - t1; say(n, name, r)
        from PIL import Image
        for i in ((10, 45, 80, 115) if not TINY else (0,)): Image.fromarray(f[i].numpy()).save(pics / f"{n}_{name.replace(' ', '_').replace('+', '_')}_{i}.png")
R["done"] = any("s" in x for x in R["full"].get("space", {}).values()); save(); say("DONE")
