#!/usr/bin/env python3
"""On a real MIOpen: workspace per convolution, and a decode whose largest request is refused, stock against pieces."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
CFG = json.loads("""{"_class_name": "AutoencoderKLLTX2Video", "_diffusers_version": "0.40.0.dev0", "block_out_channels": [256, 512, 1024, 1024], "decoder_block_out_channels": [256, 512, 512, 1024], "decoder_causal": false, "decoder_inject_noise": [false, false, false, false, false], "decoder_layers_per_block": [4, 6, 4, 2, 2], "decoder_spatial_padding_mode": "zeros", "decoder_spatio_temporal_scaling": [true, true, true, true], "down_block_types": ["LTX2VideoDownBlock3D", "LTX2VideoDownBlock3D", "LTX2VideoDownBlock3D", "LTX2VideoDownBlock3D"], "downsample_type": ["spatial", "temporal", "spatiotemporal", "spatiotemporal"], "encoder_causal": true, "encoder_spatial_padding_mode": "zeros", "in_channels": 3, "latent_channels": 128, "layers_per_block": [4, 6, 4, 2, 2], "out_channels": 3, "patch_size": 4, "patch_size_t": 1, "resnet_norm_eps": 1e-06, "scaling_factor": 1.0, "spatial_compression_ratio": 32, "spatio_temporal_scaling": [true, true, true, true], "temporal_compression_ratio": 8, "timestep_conditioning": false, "upsample_factor": [2, 2, 1, 2], "upsample_residual": [false, false, false, false], "upsample_type": ["spatiotemporal", "spatiotemporal", "temporal", "spatial"]}""")
G = 1 << 20
DEV = os.environ.get("R22K_DEV", "cuda")  # cpu: the rehearsal only (scripts/r22k/dry_probe.py)


def setup(repo):
    os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D"] = "0"
    sys.path.insert(0, str(Path(repo) / "studio" / "backend"))
    import torch
    torch.backends.miopen.immediate = True
    torch.set_grad_enabled(False)
    return torch


def ws(torch):
    F, out = torch.nn.functional, {}
    for name, xs, wshape, pad in (
        ("3d 22x19", (1, 128, 123, 176, 152), (128, 128, 3, 3, 3), (0, 1, 1)), ("3d 22x16", (1, 128, 123, 176, 128), (128, 128, 3, 3, 3), (0, 1, 1)),
        ("3d 31 frames", (1, 128, 33, 176, 152), (128, 128, 3, 3, 3), (0, 1, 1)), ("3d 256 to 512", (1, 256, 63, 88, 76), (512, 256, 3, 3, 3), (0, 1, 1)), ("3d picture", (1, 96, 3, 1024, 1024), (96, 96, 3, 3, 3), (0, 1, 1)),
        ("2d 128 1024", (1, 128, 1024, 1024), (128, 128, 3, 3), 1), ("2d 256 1024", (1, 256, 1024, 1024), (256, 256, 3, 3), 1), ("2d 256 to 128 1024", (1, 256, 1024, 1024), (128, 256, 3, 3), 1),
        ("2d 512 512", (1, 512, 512, 512), (512, 512, 3, 3), 1), ("2d 128 2048", (1, 128, 2048, 2048), (128, 128, 3, 3), 1), ("2d 1x1 256 1024", (1, 256, 1024, 1024), (128, 256, 1, 1), 0)):
        for last in (False, True):
            try:
                torch.cuda.empty_cache()
                x, w = torch.randn(xs, device = DEV, dtype = torch.bfloat16), torch.randn(wshape, device = DEV, dtype = torch.bfloat16) * 0.05
                f = torch.channels_last if len(xs) == 4 else torch.channels_last_3d
                if last: x, w = x.to(memory_format = f), w.to(memory_format = f)
                conv = F.conv3d if len(xs) == 5 else F.conv2d
                conv(x, w, None, 1, pad); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); a = torch.cuda.memory_allocated(); t = time.time()
                y = conv(x, w, None, 1, pad); torch.cuda.synchronize(); s = time.time() - t; m = lambda q: q.numel() * 2 / G
                out[name + (" last" if last else "")] = {"in": m(x), "out": m(y), "workspace": round((torch.cuda.max_memory_allocated() - a) / G - m(y)), "weight": round(m(w), 2), "ms": round(s * 1000, 1)}
                del x, w, y
            except Exception as e:
                out[name + (" last" if last else "")] = {"err": repr(e)[:200]}
    return out


def decode(torch):
    from diffusers import AutoencoderKLLTX2Video
    from core.inference import host_pinning, rocm_card_room as R, rocm_conv_pieces as P
    host_pinning.device_integrated_status = lambda device = None: False
    torch.manual_seed(0)
    vae = AutoencoderKLLTX2Video.from_config(CFG).eval()
    del vae.encoder
    vae.to(DEV, torch.bfloat16)
    z = torch.randn(1, 128, 16, 22, 19, device = DEV, dtype = torch.bfloat16)
    total = torch.cuda.get_device_properties(0).total_memory
    out = {"torch": {"v": torch.__version__, "total": total // G}}
    keep = {}

    def run(name, latents, limit, ref = None):
        torch.cuda.set_per_process_memory_fraction(1.0); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if limit: torch.cuda.set_per_process_memory_fraction(limit / total)
        o = torch.cuda.memory_stats()["num_ooms"]; c = dict(P.COUNTS); t = time.time()
        try:
            y = vae.decoder(latents, None, causal = False); torch.cuda.synchronize(); s = time.time() - t; y = y.float().cpu()
            r = {"s": round(s, 2)}
            if ref is not None: r["rel"] = float((y - keep[ref]).norm() / keep[ref].norm()); r["max"] = float((y - keep[ref]).abs().max()); r["ref_max"] = float(keep[ref].abs().max())
            keep[name] = y
        except Exception as e:
            r = {"s": round(time.time() - t, 2), "err": repr(e)[:200]}
        st = torch.cuda.memory_stats()
        r.update(ooms = st["num_ooms"] - o, peak = st["allocated_bytes.all.peak"] // G, held = st["reserved_bytes.all.peak"] // G, counts = {k: P.COUNTS[k] - c[k] for k in c}, limit = (limit or 0) // G)
        out[name] = r; print("DECODE", name, r, file = sys.stderr, flush = True)

    run("first", z, None); run("free", z, None, "first")
    limit = (out["free"]["peak"] - 600) * G  # the workspace of the last stage no longer fits, everything else does
    run("stock", z, limit, "free"); run("tile 22x16, same limit", z[..., :16], limit)
    out["installed"] = {"n": P.install(vae)}
    run("free, installed", z, None, "free"); run("pieces", z, limit, "free"); run("pieces again", z, limit, "free")
    return out


def refused(torch):
    """One convolution whose workspace is refused: PyTorch's own way against pieces. 2D must raise, 3D is slow and silent."""
    from core.inference import host_pinning, rocm_conv_pieces as P
    host_pinning.device_integrated_status = lambda device = None: False
    total, out = torch.cuda.get_device_properties(0).total_memory, {}
    for name, xs, conv in (
        ("3d 22x19", (1, 128, 123, 176, 152), (torch.nn.Conv3d, 128, 128, (0, 1, 1))), ("3d picture", (1, 96, 3, 1024, 1024), (torch.nn.Conv3d, 96, 96, (0, 1, 1))),
        ("2d 128 1024", (1, 128, 1024, 1024), (torch.nn.Conv2d, 128, 128, 1)), ("2d 256 1024", (1, 256, 1024, 1024), (torch.nn.Conv2d, 256, 256, 1))):
        if DEV == "cpu": xs = xs[:2] + tuple(max(3, n // 8) for n in xs[2:])
        mod = conv[0](conv[1], conv[2], 3, padding = conv[3]).to(DEV, torch.bfloat16)
        x = torch.randn(xs, device = DEV, dtype = torch.bfloat16)
        torch.cuda.set_per_process_memory_fraction(1.0); want = mod(x); mod(x); torch.cuda.synchronize(); want = want.float().cpu()
        got = want.numel() * 2; need = int(got + 0.65 * (x.numel() * 2 + got)) // G  # the output and 2/3 of a workspace of both: too little for it, enough for pieces of a quarter
        for arm in ("free", "stock", "pieces"):
            if arm == "pieces": P.install(torch.nn.Sequential(mod))
            torch.cuda.empty_cache(); torch.cuda.set_per_process_memory_fraction(1.0 if arm == "free" else (torch.cuda.memory_allocated() + need * G) / total)
            o, c, t = torch.cuda.memory_stats()["num_ooms"], dict(P.COUNTS), time.time()
            try: y = mod(x); torch.cuda.synchronize(); r = {"s": round(time.time() - t, 3)}; y = y.float().cpu(); r["rel"] = float((y - want).norm() / want.norm())
            except torch.OutOfMemoryError as e: r = {"s": round(time.time() - t, 3), "raised": str(e)[:110]}
            y = None; r.update(ooms = torch.cuda.memory_stats()["num_ooms"] - o, counts = {k: P.COUNTS[k] - c[k] for k in c}); out[f"{name} {arm}"] = r; print("REFUSED", name, arm, r, file = sys.stderr, flush = True)
        torch.cuda.set_per_process_memory_fraction(1.0); del x, mod, want
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkout", default = "."); p.add_argument("--out"); p.add_argument("--state", default = "head"); p.add_argument("--one"); a, _ = p.parse_known_args()
    if a.one:
        torch = setup(a.checkout); r = {"ws": ws, "refused": refused, "decode": decode}[a.one](torch); print("RESULT " + json.dumps(r)); return
    runs = {}
    if a.state == "head" and subprocess.run([sys.executable, "-c", "import diffusers; diffusers.AutoencoderKLLTX2Video"]).returncode:
        spec = ["diffusers==0.42.1", "accelerate", "safetensors", "structlog"]
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", *spec]).returncode: subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, *spec])
    for one in ("ws", "refused", "decode") if a.state == "head" else ():
        env = dict(os.environ, UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D = "0")
        q = subprocess.run([sys.executable, __file__, "--checkout", a.checkout, "--one", one], capture_output = True, text = True, env = env, timeout = 2700)
        line = [l for l in q.stdout.splitlines() if l.startswith("RESULT ")]
        runs[one] = json.loads(line[0][7:]) if line else {"error": f"exit {q.returncode} {q.stderr[-1500:]}"}
        print(one, json.dumps(runs[one]), q.stderr[-1500:], flush = True)
    Path(a.out).parent.mkdir(parents = True, exist_ok = True); Path(a.out).write_text(json.dumps({"state": a.state, "runs": runs}))


main()
