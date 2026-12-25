#!/usr/bin/env python3
"""MiniMax-H3 video VAE encoder alone on the GPU. prep DIR | conv DIR | arm DIR --arm X | cmp DIR"""
import argparse, json, math, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("mode"); p.add_argument("dir"); p.add_argument("--arm", default = "main"); p.add_argument("--input", default = "fox"); p.add_argument("--size", default = "480"); p.add_argument("--frames", type = int, default = 17); p.add_argument("--find", type = int, default = 0); p.add_argument("--reps", type = int, default = 2); p.add_argument("--only", default = ""); p.add_argument("--tag", default = ""); p.add_argument("--shapes", type = int, default = 99); a = p.parse_args()
D = Path(a.dir); D.mkdir(parents = True, exist_ok = True); sys.path.insert(0, os.environ["R22O_BACKEND"])
import torch, torch.nn as nn, torch.nn.functional as F
c = torch.cuda; GB = 1e9; T00 = time.time()
def say(*x): print(*x, flush = True)
def sync(): c.synchronize() if c.is_available() else None


def prep():
    from huggingface_hub import hf_hub_download
    from core.inference import video_minimax_h3_vae_hosted as HO
    from core.inference.video_minimax_h3 import H3_COMPONENT_REPO, H3_VIDEO_VAE
    cfg = json.loads(Path(hf_hub_download("MiniMaxAI/MiniMax-H3", "vae/config.json")).read_text()); t = time.time(); f = hf_hub_download(H3_COMPONENT_REPO, H3_VIDEO_VAE); say("PREP download", round(time.time() - t, 1), "s")
    vae = HO.load_h3_hosted_vae(f, cfg, torch.float16); torch.save({"config": cfg, "encoder": vae.encoder.state_dict(), "quant": vae.quant_conv.state_dict()}, D / "enc.pt")
    import av
    with av.open(str(Path(__file__).with_name("ref.mp4"))) as v: fr = torch.stack([torch.from_numpy(q.to_ndarray(format = "rgb24")) for q in v.decode(video = 0)])
    torch.save(fr.permute(3, 0, 1, 2)[None].contiguous(), D / "px.pt"); say("PREP frames", tuple(fr.shape), "encoder dtype", vae.encoder.conv_in.weight.dtype)


def load():
    from diffusers import AutoencoderKLMiniMaxH3
    s = torch.load(D / "enc.pt", map_location = "cpu"); cfg = dict(s["config"], decoder_num_layers = 1); vae = AutoencoderKLMiniMaxH3.from_config(cfg).eval().requires_grad_(False); vae.decoder = None
    vae.encoder.load_state_dict(s["encoder"], strict = True); vae.quant_conv.load_state_dict(s["quant"], strict = True); vae.encoder.float(); vae.quant_conv.float(); vae.to("cuda")
    try:
        from core.inference.diffusion_speed import _enable_miopen_immediate
        if not a.find: say("miopen immediate", _enable_miopen_immediate(None))
    except Exception as e: say("immediate failed", repr(e))
    try:
        from utils.hardware.hardware import _configure_rocm_miopen
        _configure_rocm_miopen(torch)
    except Exception as e: say("cutoff not set", repr(e))
    return vae


def pixels():
    x = torch.load(D / "px.pt")[:, :, :a.frames].cuda()
    if a.input == "noise": x = torch.randint(0, 256, x.shape, dtype = torch.uint8, device = "cuda", generator = torch.Generator("cuda").manual_seed(0))
    if a.input == "flicker": x = torch.zeros_like(x); x[:, :, ::2] = 255; x[..., ::7] = 0
    if a.size in ("1080", "768"):
        x = torch.cat([F.interpolate(x[0, :, i : i + 1].transpose(0, 1).float(), size = (1080, 1920) if a.size == "1080" else (768, 1344), mode = "bicubic").round_().clamp_(0, 255).byte() for i in range(x.shape[2])]).transpose(0, 1)[None]
    return x


# ---- lowerings of one causal conv: x is the unpadded 5D input
def geom(m, x):
    pad = int(getattr(m, "spatial_padding", 0) or 0); front = int(getattr(m, "temporal_padding", 0) or 0); kt = m.kernel_size[0]; st = m.stride[0]
    return pad, front, kt, st, (x.shape[2] + front - kt) // st + 1
def low_conv3d(m, x, dt, chunk = 0):
    pad, front, kt, st, n = geom(m, x); y = x.to(dt)
    if pad: y = F.pad(y, (pad,) * 4 + (0, 0), mode = "reflect")
    if front: y = F.pad(y, (0, 0, 0, 0, front, 0))
    return F.conv3d(y, m.weight.to(dt), m.bias.to(dt), stride = m.stride)
def low_tap(m, x, dt, chunk = 0):
    pad, front, kt, st, n = geom(m, x); B, C, T, H, W = x.shape; w = m.weight.to(dt); chunk = chunk or n; out = []
    for t0 in range(0, n, chunk):
        k_n = min(chunk, n - t0); acc = None
        for k in range(kt - 1, -1, -1):
            j = [q for q in range(t0, t0 + k_n) if q * st + k - front >= 0]
            if not j: continue
            i0 = j[0] * st + k - front; f = x[:, :, i0 : i0 + st * (len(j) - 1) + 1 : st].transpose(1, 2).reshape(B * len(j), C, H, W).to(dt)
            if pad: f = F.pad(f, (pad,) * 4, mode = "reflect")
            y = F.conv2d(f, w[:, :, k].contiguous(), None, m.stride[1:]).float()
            if acc is None: acc = y
            else: acc[j[0] - t0 :].add_(y)
        out.append(acc.add_(m.bias.float().view(1, -1, 1, 1)))
    y = torch.cat(out) if len(out) > 1 else out[0]; return y.view(B, n, *y.shape[1:]).transpose(1, 2).contiguous().to(dt)
def low_stack(m, x, dt, chunk = 0, cl = False):
    """One Conv2d whose input channels are the kt frames side by side: the time sum happens inside the convolution."""
    pad, front, kt, st, n = geom(m, x); B, C, T, H, W = x.shape; O = m.weight.shape[0]; w = m.weight.to(dt).transpose(1, 2).reshape(O, kt * C, *m.kernel_size[1:]); chunk = chunk or n; out = []
    if kt == 1: return low_conv3d(m, x, dt)
    if cl: w = w.contiguous(memory_format = torch.channels_last)
    for t0 in range(0, n, chunk):
        k_n = min(chunk, n - t0); f = torch.zeros((k_n, kt, C, H, W), dtype = dt, device = x.device)
        for k in range(kt):
            j = [q for q in range(t0, t0 + k_n) if q * st + k - front >= 0]
            if j: i0 = j[0] * st + k - front; f[j[0] - t0 :, k] = x[0, :, i0 : i0 + st * (len(j) - 1) + 1 : st].transpose(0, 1)
        f = f.view(k_n, kt * C, H, W)
        if pad: f = F.pad(f, (pad,) * 4, mode = "reflect")
        if cl: f = f.contiguous(memory_format = torch.channels_last)
        out.append(F.conv2d(f, w, m.bias.to(dt), m.stride[1:]))
    y = torch.cat(out) if len(out) > 1 else out[0]; return y[None].transpose(1, 2).contiguous()
def low_triton(m, x, dt, chunk = 0):
    from core.inference import diffusion_rocm_triton_conv3d as TR
    mod = TR._kernels(); assert mod is not None, TR._STATE.get("import_error")
    pad, front, kt, st, n = geom(m, x); y = x.to(dt)
    if pad: y = F.pad(y, (pad,) * 4 + (0, 0), mode = "reflect")
    if front: y = F.pad(y, (0, 0, 0, 0, front, 0))
    return mod.conv3d(y.contiguous(), m.weight.to(dt), m.bias.to(dt), m.stride, (0, 0, 0), (1, 1, 1))
f32, f16, b16 = torch.float32, torch.float16, torch.bfloat16
LOW = {"conv3d32": (low_conv3d, f32, 0), "tap32": (low_tap, f32, 0), "tap32c2": (low_tap, f32, 2), "stack32": (low_stack, f32, 0), "stack32c2": (low_stack, f32, 2), "conv3d16": (low_conv3d, f16, 0), "tap16": (low_tap, f16, 0), "tap16c4": (low_tap, f16, 4), "stack16": (low_stack, f16, 0), "stack16c4": (low_stack, f16, 4), "stack16c1": (low_stack, f16, 1),
       "stack16cl": (lambda m, x, dt, ch: low_stack(m, x, dt, ch, True), f16, 0), "conv3db16": (low_conv3d, b16, 0), "tapb16": (low_tap, b16, 0), "stackb16": (low_stack, b16, 0), "triton16": (low_triton, f16, 0), "triton32": (low_triton, f32, 0)}


def patch(vae, name):
    """name = lowering[+all]: with +all the whole encoder runs in the lowering's dtype, without it only the convolutions do."""
    if name == "main": return
    if name.startswith("studio"):   # what a Studio load installs; studio_eager keeps float32
        from core.inference import video_minimax_h3_vae as H
        import types; say("levers", H.apply_h3_vae_speedups(vae, speed_mode = "eager" if name.endswith("eager") else "default", workflow = "ref2va")); vae._calls = getattr(vae, H.H3_VAE_LEVER_CALLS_ATTR, None); return
    low, _, mode = name.partition("+"); fn, dt, ch = LOW[low]
    for m in vae.encoder.modules():
        if type(m).__name__ != "MiniMaxH3VideoCausalConv3d": continue
        m.forward = lambda x, m = m: fn(m, x, dt, ch).to(x.dtype)
    if mode == "all":
        vae.encoder.to(dt); old = vae.encoder.forward; vae.encoder.forward = lambda x: old(x.to(dt)).float()


def tiles(vae, px):
    from diffusers.modular_pipelines.minimax_h3 import encoders as E
    mean = torch.tensor((0.485, 0.456, 0.406), device = "cuda").view(1, 3, 1, 1, 1); std = torch.tensor((0.229, 0.224, 0.225), device = "cuda").view(1, 3, 1, 1, 1); out = []
    for s in range(0, px.shape[2], 17):
        q = px[:, :, s : s + 17]
        if q.shape[2] < 17: q = torch.cat([q, px[:, :, -1:].repeat(1, 1, 17 - q.shape[2], 1, 1)], 2)
        out.append(vae._encode_clip((q.float().div(255) - mean) / std))
    return torch.cat(out, 2)


def arm():
    vae = load(); patch(vae, a.arm); px = pixels(); times = []; inner = vae.encoder.forward
    def timed(x): sync(); t = time.perf_counter(); y = inner(x); sync(); times.append(round(time.perf_counter() - t, 3)); return y
    vae.encoder.forward = timed; sync(); c.empty_cache(); c.reset_peak_memory_stats(); base = c.memory_allocated(); free0 = c.mem_get_info()[0]; t = time.time()
    with torch.no_grad(): z = tiles(vae, px)
    sync(); s = time.time() - t; med = sorted(times)[len(times) // 2]
    r = dict(arm = a.arm, tag = a.tag, size = a.size, input = a.input, frames = a.frames, find = a.find, tiles = len(times), total_s = round(s, 2), first_tile_s = times[0], tile2_s = times[1] if len(times) > 1 else None, tile_median_s = med, peak_above_gb = round((c.max_memory_allocated() - base) / GB, 2), reserved_gb = round(c.max_memory_reserved() / GB, 2), driver_gb = round((free0 - c.mem_get_info()[0]) / GB, 2), finite = bool(torch.isfinite(z).all()), calls = getattr(vae, "_calls", None))
    mean = z.float().chunk(2, 1)[0]; ref = D / f"ref_{a.input}_{a.size}_{a.frames}.pt"
    if (a.arm == "main" or a.input != "fox" and a.arm == "studio_eager") and not ref.exists(): torch.save(mean.cpu(), ref)
    if ref.exists():
        q = torch.load(ref).double(); d = mean.cpu().double() - q; mse = float(d.pow(2).mean()); rng = float(q.max() - q.min()); r.update(psnr = 999.0 if mse == 0 else round(10 * math.log10(rng * rng / mse), 2), max_diff = float(d.abs().max()), rel_l2 = float(d.norm() / q.norm()))
    say("ARM", json.dumps(r))


def conv():
    vae = load(); px = pixels()[..., :256, :256]; shapes = {}; use = {}; kinds = {}
    for n, m in vae.encoder.named_modules():
        if type(m).__name__ == "MiniMaxH3VideoCausalConv3d":
            m.register_forward_pre_hook(lambda m, i, n = n: (use.setdefault((tuple(i[0].shape), tuple(m.weight.shape), m.stride), []).append(n), shapes.setdefault((tuple(i[0].shape), tuple(m.weight.shape), m.stride), (n, m, i[0].cpu())))[0] and None)
    def wrap(m, kind):
        old = m.forward
        def f(x): sync(); t = time.perf_counter(); y = old(x); sync(); kinds[kind] = kinds.get(kind, 0) + time.perf_counter() - t; return y
        m.forward = f
    with torch.no_grad():
        tiles(vae, px)
        for n, m in vae.encoder.named_modules():
            if type(m).__name__ == "MiniMaxH3VideoCausalConv3d": m._forward_pre_hooks.clear(); wrap(m, "conv")
            elif type(m).__name__ == "MiniMaxH3VideoGroupNorm": wrap(m, "norm")
        for _ in range(2): kinds.clear(); sync(); t = time.perf_counter(); tiles(vae, px); sync(); say("PROFILE main tile", round(time.perf_counter() - t, 3), "s", {k: round(v, 3) for k, v in kinds.items()})
        names = a.only.split(",") if a.only else [n for n in LOW if "triton" not in n]; total = {n: 0.0 for n in names}; dead = set()
        vae.encoder.float()
        for m in vae.encoder.modules(): m.__dict__.pop("forward", None)
        for i, (k, (n, m, x)) in enumerate(list(shapes.items())[: a.shapes]):
            x = x.cuda(); want = low_conv3d(m, x, f32); w2 = want.double().norm()
            for v in names:
                if v in dead: continue
                fn, dt, ch = LOW[v]; print(f"@@ {n} {tuple(x.shape)} {v}", file = sys.stderr, flush = True)
                try:
                    c.empty_cache(); c.reset_peak_memory_stats(); b = c.memory_allocated(); ts = []
                    for _ in range(a.reps + 1): sync(); t = time.perf_counter(); y = fn(m, x, dt, ch); sync(); ts.append(time.perf_counter() - t)
                    err = float((y.double() - want.double()).norm() / w2); total[v] += min(ts[1:]) * len(use[k]); say("CONV", n, f"x{len(use[k])}", tuple(x.shape), "->", tuple(m.weight.shape), v, f"first {ts[0]:.3f} warm {min(ts[1:]):.4f} s", f"peak {(c.max_memory_allocated() - b) / GB:.2f} GB", f"rel {err:.2e}"); del y
                except Exception as e: say("CONV", n, v, "FAILED", repr(e)[:300]); dead.add(v)
            del x, want
        say("TOTAL per tile", json.dumps({k: round(v, 3) for k, v in total.items() if k not in dead}))


def exact():
    """Error of every form against the encoder in float64 on the CPU: three tiles, moments of the encoder."""
    import copy
    vae = load(); px = pixels(); T = {"fox left": px[..., 128:384, 100:356], "fox right": px[..., 200:456, 420:676], "noise": torch.randint(0, 256, (1, 3, 17, 256, 256), dtype = torch.uint8, device = "cuda", generator = torch.Generator("cuda").manual_seed(0))}
    mean = torch.tensor((0.485, 0.456, 0.406), device = "cuda").view(1, 3, 1, 1, 1); std = torch.tensor((0.229, 0.224, 0.225), device = "cuda").view(1, 3, 1, 1, 1); X = {k: (v.float().div(255) - mean) / std for k, v in T.items()}; ref = {}
    with torch.no_grad():
        cpu = copy.deepcopy(vae.encoder).cpu().double()
        for k, x in X.items(): t = time.time(); ref[k] = cpu(x.cpu().double()); say("EXACT", k, "float64 on the CPU", round(time.time() - t, 1), "s")
        del cpu; stock = copy.deepcopy(vae.encoder)
        for name in ("main", "studio", "tap32", "tap32c2", "stack32", "stack16+all", "tap16+all"):
            vae.encoder = copy.deepcopy(stock); vae.__dict__.pop("_unsloth_h3_vae_levers", None); patch(vae, name)
            for k, x in X.items():
                y = vae.encoder(x).cpu().double(); d = y - ref[k]; m = ref[k].chunk(2, 1)[0]; dm = d.chunk(2, 1)[0]; mse = float(dm.pow(2).mean())
                say("EXACT", name, "|", k, "| rel", f"{float(d.norm() / ref[k].norm()):.3e}", "| max", f"{float(d.abs().max()):.3e}", "| mean latents PSNR", round(10 * math.log10(float(m.max() - m.min()) ** 2 / mse), 2))


{"prep": prep, "arm": arm, "conv": conv, "exact": exact}[a.mode](); say("DONE", a.mode, a.arm, round(time.time() - T00, 1), "s")
