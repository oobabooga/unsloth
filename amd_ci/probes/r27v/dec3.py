"""The MiniMax-H3 video decoder on Strix Halo under Windows: padded 16-bit weights against INT8 everywhere, two stored latents.
argv: BACKEND_DIR OUT_JSON load MODE CHUNKS   (one fresh process per way to place the weights: time, host memory left behind)
      BACKEND_DIR OUT_JSON all MINUTES        (chunks and whole decodes). R27V_TINY=1: a small random decoder on the CPU (rehearsal)."""
import gc, json, logging, os, subprocess, sys, time, traceback
from pathlib import Path
T0 = time.time(); sys.path.insert(0, sys.argv[1]); OUT = Path(sys.argv[2]); WHAT = sys.argv[3]; HERE = Path(__file__).resolve().parent; TINY = os.environ.get("R27V_TINY") == "1"
os.environ["UNSLOTH_H3_VAE_ROCM_PITCH"] = "1"; logging.basicConfig(level = logging.WARNING)
import psutil, torch, torch.nn.functional as F
from core.inference import video_minimax_h3_vae as H, diffusion_native_w8a8_rdna as RD, diffusion_rocm_weight_pitch as RP
from core.inference.diffusion_convrot import build_convrot_hadamard
torch.set_grad_enabled(False); cuda = torch.cuda.is_available(); dev = torch.device("cuda", 0) if cuda else torch.device("cpu"); sync = torch.cuda.synchronize if cuda else (lambda: None); log = logging.getLogger("r27v")
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush = True)
R = {"versions": [torch.__version__, str(torch.version.hip), sys.platform], "chunk": {}, "full": {}, "errors": {}}; OUT.parent.mkdir(parents = True, exist_ok = True)
def save(): R["s"] = round(time.time() - T0); OUT.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
def finish(): save(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)
def timed(f): sync(); t = time.perf_counter(); o = f(); sync(); return o, time.perf_counter() - t
def mem():
    m = psutil.Process().memory_info(); g = 2.0**30; r = {"private": round(getattr(m, "private", m.rss) / g, 2), "rss": round(m.rss / g, 2), "machine available": round(psutil.virtual_memory().available / g, 2)}
    if cuda: r.update(card = round(torch.cuda.memory_allocated() / g, 2), reserved = round(torch.cuda.memory_reserved() / g, 2), card_free = round(torch.cuda.mem_get_info()[0] / g, 2))
    return r
def pinned_pad(dec):
    """Padded weights through one pinned host buffer that every weight reuses."""
    ls = [m for m in dec.modules() if type(m) is torch.nn.Linear and m.weight.shape[1] >= 1024 and m.weight.dtype in (torch.bfloat16, torch.float16)]
    big = max((m.weight.shape[0] * (m.weight.shape[1] + 64) for m in ls), default = 0); buf = torch.empty(big, dtype = torch.bfloat16, pin_memory = cuda) if big else None
    for m in ls: n, k = m.weight.shape; h = buf[: n * (k + 64)].view(n, k + 64); h[:, :k].copy_(m.weight.data); c = torch.empty(n, k + 64, dtype = h.dtype, device = dev); c.copy_(h); m.weight.data = c[:, :k]
    del buf; return len(ls)
def load(dtype, mode):
    if TINY:
        from diffusers import AutoencoderKLMiniMaxH3
        torch.manual_seed(0); v = AutoencoderKLMiniMaxH3(block_out_channels = (8, 8, 16, 16, 16, 16), layers_per_block = 1, norm_num_groups = 4, decoder_num_layers = 4, decoder_num_attention_heads = 4, decoder_attention_head_dim = 64); pin = set(type(v)._keep_in_fp32_modules)
        for n, p in v.named_parameters():
            if not pin.intersection(n.split(".")): p.data = p.data.to(dtype)
        v = v.eval(); H._install_decoder(v); H._install_tile_batch(v); return v, {}
    from huggingface_hub import hf_hub_download
    from core.inference.video_minimax_h3 import H3_COMPONENT_REPO, H3_VIDEO_VAE
    from core.inference.video_minimax_h3_vae_hosted import load_h3_hosted_vae
    cfg = json.load(open(hf_hub_download("MiniMaxAI/MiniMax-H3", "vae/config.json", token = False))); f = hf_hub_download(H3_COMPONENT_REPO, H3_VIDEO_VAE, token = False)
    torch.zeros(1, device = dev); i = {"before": mem()}; t = time.perf_counter(); v = load_h3_hosted_vae(f, cfg, dtype, logger = log); i["read s"] = round(time.perf_counter() - t, 2); t = time.perf_counter()
    if mode == "early": i["padded"] = H.place_rocm_decoder_pitch(v, dev, speed_mode = "default", logger = log)
    if mode == "pinned": i["padded"] = pinned_pad(v.decoder)
    v = v.to(dev); i["after to"] = mem()
    if mode == "card": i["padded"] = RP.pad_weights(v.decoder, log, family = "minimax-h3 vae")
    sync(); i["place s"] = round(time.perf_counter() - t, 2); gc.collect(); torch.cuda.empty_cache(); i["after"] = mem(); v.enable_tiling(); i["levers"] = H.apply_h3_vae_speedups(v, speed_mode = "default", logger = log); return v, i
Z = {n: (torch.randn(1, 24, 12, 16, 20) if TINY else torch.load(HERE / f"{n}.pt")).to(dev) for n in ("space", "bunny")}
os.environ[H.H3_VAE_TILE_BATCH_ENV] = "4"; ch = lambda v: v._decode_clip(Z["space"][:, :, 5:12].to(torch.bfloat16))
if WHAT == "load":
    v, i = load(torch.bfloat16, sys.argv[4]); i["chunk s"] = [round(timed(lambda: ch(v))[1], 2) for _ in range(int(sys.argv[5]))]; gc.collect()
    if cuda: torch.cuda.empty_cache()
    i["end"] = mem(); R.update(mode = sys.argv[4], load = i); print("LOAD", json.dumps(R["load"]), sys.argv[4], flush = True); finish()

LIMIT = float(sys.argv[4]) * 60; left = lambda: LIMIT - (time.time() - T0)
v, R["load"] = load(torch.bfloat16, "early"); d = v.decoder; say(R["load"]); save()
LS = [m for m in d.modules() if type(m) is torch.nn.Linear and m.weight.stride(0) > m.weight.shape[1]]; PAD = [m.weight.data for m in LS]; FLAT = [w.clone(memory_format = torch.contiguous_format) for w in PAD]; R["padded layers"] = len(LS)
# ---- INT8 codes of every block, from the 16-bit file
v16, _ = load(torch.float16, "main"); C = []; R["rdna"] = bool(cuda and RD.prepare(dev))
if TINY: RD._STATE["rotq"], RD._STATE["mm"] = RD.reference_rotq, RD.reference_mm
def build():
    had = build_convrot_hadamard(256, device = dev, dtype = torch.float32)
    for b in v16.decoder.transformer_blocks:
        C.append({n: (lambda q: (q[0].contiguous(), q[1].view(torch.float32).contiguous()))(H._quantize_int8_weight(m.weight.data.float(), had)) for n, m in (("q", b.attn.to_q), ("k", b.attn.to_k), ("v", b.attn.to_v), ("o", b.attn.to_out[0]), ("p", b.ff.net[0].proj), ("d", b.ff.net[2]))})
R["int8 build s"] = round(timed(build)[1], 2); del v16; gc.collect(); CALLS = [0, 0]; ON = [False]; stock = H._fast_block_stack
if cuda: torch.cuda.empty_cache()
from core.inference import diffusion_int8_attention as IA
if cuda: R["attn8"] = dict(IA.verdict(dev, torch.bfloat16, 32, 64, timed = False))
def stack(dec, hs, cos, sin, dt):
    if not ON[0]: return stock(dec, hs, cos, sin, dt)
    bl = dec.transformer_blocks; B, S, D = hs.shape; h = hs.to(H._residual_dtype(hs, bl)).contiguous(); x = H._add_rmsnorm(h, None, None, bl[0].norm1, dt); c2, s2 = cos.reshape(-1, cos.shape[-1]), sin.reshape(-1, sin.shape[-1]); CALLS[0] += 1
    for i, b in enumerate(bl):
        a, w = b.attn, C[i]; mm = lambda n, m, q: RD.w8a8_mm(q[0], q[1], *w[n], m.bias, dt)
        r = RD.rotq(x, 256); q, k, u = mm("q", a.to_q, r), mm("k", a.to_k, r), mm("v", a.to_v, r); H._qk_norm_rope_(q, c2, s2, a.heads, a.norm_q.eps); H._qk_norm_rope_(k, c2, s2, a.heads, a.norm_k.eps); q, k, u = (t.view(B, S, a.heads, -1) for t in (q, k, u))
        o = (F.scaled_dot_product_attention(*(t.permute(0, 2, 1, 3) for t in (q, k, u))).permute(0, 2, 1, 3) if TINY else IA.int8_attention_impl(q, k, u)).reshape(B, S, D)
        x = H._add_rmsnorm(h, mm("o", a.to_out[0], RD.rotq(o, 256)), b.scale1, b.norm2, dt); o = mm("d", b.ff.net[2], RD.rotq(H._swiglu(mm("p", b.ff.net[0].proj, RD.rotq(x, 256))), 256))
        if i + 1 < len(bl): x = H._add_rmsnorm(h, o, b.scale2, bl[i + 1].norm1, dt)
        else: h.add_(o * b.scale2)
    return h
H._fast_block_stack = stack
# tiles a call, padded, late bias, INT8 attention, INT8 everywhere
ARMS = {"main": (4, 0, 0, 0, 0), "pad": (4, 1, 0, 0, 0), "pad four parts": (4, 1, 1, 1, 0), "pad one parts": (1, 1, 1, 1, 0), "pad one bias": (1, 1, 1, 0, 0), "int8 one": (1, 0, 0, 0, 1), "int8 two": (2, 0, 0, 0, 1), "int8 four": (4, 0, 0, 0, 1)}
def arm(n):
    t, p, b, a, ON[0] = ARMS[n]; d._unsloth_late_bias, d._unsloth_int8_attention = bool(b), bool(a) and not TINY; os.environ[H.H3_VAE_TILE_BATCH_ENV] = str(t)
    for m, w in zip(LS, PAD if p else FLAT): m.weight.data = w
say("built", R["int8 build s"], R["rdna"], R["padded layers"])
for r in range(3):
    for n in (list(ARMS) if r % 2 else list(ARMS)[::-1]):
        try:
            arm(n); o, t = timed(lambda: ch(v)); del o
            if r: R["chunk"].setdefault(n, []).append(round(t, 3)); say("CHUNK", n, round(t, 3))
        except Exception: R["errors"]["chunk " + n] = traceback.format_exc()[-600:]
    save()
LP = None
if not TINY:
    try:
        D = str(OUT.parent / "lp"); q = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", D, "lpips", "scipy", "tqdm"], capture_output = True, text = True, timeout = 240); assert q.returncode == 0, q.stderr[-300:]
        sys.path.append(D); import lpips; LP = lpips.LPIPS(net = "alex", verbose = False).to(dev).eval()
    except Exception as e: R["errors"]["lpips"] = repr(e)[:400]
MEAN, STD = (torch.tensor(x, device = dev).view(3, 1, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))); u8 = lambda o: ((o[0].float() * STD + MEAN).clamp(0, 1) * 255).round().to(torch.uint8)
REF = {}; pics = OUT.parent / "pics"; pics.mkdir(exist_ok = True); last = [75.0]
def whole(c, n):
    if left() < 1.15 * last[0] + 10: R["errors"][f"no time {c} {n} {len(R['full'])}"] = 1; return
    t1 = time.time()
    try:
        arm(n)
        if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = torch.cuda.memory_allocated()
        c0, a0 = CALLS[0], IA.STATS["triton"]; o, t = timed(lambda: v.decode(Z[c], return_dict = False)[0]); f = u8(o); q = {"s": round(t, 2), "finite": bool(torch.isfinite(o).all()), "int8 stacks": CALLS[0] - c0, "int8 attention calls": IA.STATS["triton"] - a0}; del o
        if cuda: q["peak"] = round((torch.cuda.max_memory_allocated() - m0) / 2**30, 2)
        if c not in REF: REF[c] = f
        else:
            e = 0.0; mx = 0; P = []
            for j in range(f.shape[1]): g = (f[:, j].float() - REF[c][:, j].float()).abs(); mx = max(mx, int(g.max())); P.append(float(10 * torch.log10(255**2 / (g**2).mean().clamp(min = 1e-9)))); e += float(g.mean())
            q.update(max = mx, mean = round(e / f.shape[1], 4), psnr = round(sum(P) / len(P), 2))
            if LP is not None: l = [float(LP(f[:, j][None].float() / 127.5 - 1, REF[c][:, j][None].float() / 127.5 - 1)) for j in range(0, f.shape[1], 4)]; q.update({"lpips": round(sum(l) / len(l), 6), "lpips worst": round(max(l), 6)})
        k = len(R["full"].get(c + " " + n, []))
        if LP is None and k == 0 and not TINY:
            from PIL import Image
            for j in range(0, f.shape[1], 12): Image.fromarray(f[:, j].permute(1, 2, 0).cpu().numpy()).save(pics / f"{c}_{n.replace(' ', '_')}_{j}.png")
        R["full"].setdefault(c + " " + n, []).append(q); say("WHOLE", c, n, q); last[0] = time.time() - t1
    except Exception: R["errors"][f"{c} {n}"] = traceback.format_exc()[-800:]; say(R["errors"])
    save()
W = ("main", "pad", "pad four parts", "pad one parts", "int8 one", "int8 two", "int8 four")
for n in W: whole("space", n)
S = {n: R["full"][f"space {n}"][0]["s"] for n in W if f"space {n}" in R["full"]}; best = [min(x, key = S.get) for x in ([n for n in S if n.startswith("pad")], [n for n in S if n.startswith("int8")]) if x]; R["best"] = best
for n in best + ["main"]: whole("space", n)
for n in ["main"] + best + best[::-1] + ["main"]: whole("bunny", n)
R["race"] = RD.race_report() if cuda else None; R["done"] = len(S) == len(W) and not any(k.startswith(("space", "bunny")) for k in R["errors"]); print("RESULT", json.dumps(R, default = str), flush = True); finish()
