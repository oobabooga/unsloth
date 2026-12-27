"""Decode one clip with the Wan 2.2 5B decoder through one Studio tree, one process per arm.
  python bench_decode.py TREE NAME OUT.json [--wino 0|1] [--ref REF.pt | --make-ref REF.pt] [--strip MIB] [--cfg JSON] [--size HxW] [--frames N] [--dry]
OUT gets seconds per decode, peak memory, the router's counts and dB to REF (a 32-bit decode made with the router off)."""
import argparse, json, logging, os, sys, time
p = argparse.ArgumentParser(); p.add_argument("tree"); p.add_argument("name"); p.add_argument("out"); p.add_argument("--wino"); p.add_argument("--ref"); p.add_argument("--make-ref"); p.add_argument("--strip", type = int); p.add_argument("--cfg"); p.add_argument("--dry", action = "store_true"); p.add_argument("--prof", action = "store_true")
p.add_argument("--rms", action = "store_true"); p.add_argument("--nocb", action = "store_true"); p.add_argument("--noflat", action = "store_true"); p.add_argument("--pair", action = "store_true"); p.add_argument("--latent"); p.add_argument("--png"); p.add_argument("--vae", default = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"); p.add_argument("--frames", type = int, default = 13); p.add_argument("--size", default = "44x80"); p.add_argument("--n", type = int, default = 4); a = p.parse_args()
if a.wino is not None: os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_WINOGRAD"] = a.wino
os.environ["UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD"] = "0"  # kernels are compiled in the first decode, which is not timed
sys.path.insert(0, os.path.join(a.tree, "studio", "backend"))
import torch
from diffusers import AutoencoderKLWan
from core.inference import diffusion_rocm_triton_conv3d as R
assert os.path.abspath(R.__file__).startswith(os.path.abspath(a.tree)), R.__file__
logging.basicConfig(level = logging.INFO, stream = sys.stdout)
dev = "cpu" if a.dry else "cuda"; dtype = torch.float32 if a.make_ref else torch.bfloat16; h, w = map(int, a.size.split("x"))
if a.dry:
    torch.manual_seed(0); vae = AutoencoderKLWan(base_dim = 16, z_dim = 48, dim_mult = [1, 2, 4, 4], num_res_blocks = 1, is_residual = True, in_channels = 12, out_channels = 12, patch_size = 2, scale_factor_spatial = 16, decoder_base_dim = 16)
else: vae = AutoencoderKLWan.from_pretrained(a.vae, subfolder = "vae", torch_dtype = dtype)
vae = vae.to(dev, dtype).eval().requires_grad_(False); g = torch.Generator().manual_seed(0)
# A smooth latent as a sampler leaves it: noise at a quarter of the size, enlarged, plus a little fine noise
z = torch.nn.functional.interpolate(torch.randn(1, 48, a.frames, max(1, h // 4), max(1, w // 4), generator = g), (a.frames, h, w), mode = "trilinear"); z = (z + 0.15 * torch.randn(1, 48, a.frames, h, w, generator = g)).to(dev, dtype)
if a.latent: z = torch.load(a.latent)[:, :, :a.frames].to(dev, dtype)
if a.strip:
    from core.inference.rocm_triton_conv3d import _utils; _utils.WINOGRAD_STRIP_BYTES = a.strip << 20
if a.cfg:
    from core.inference.rocm_triton_conv3d import _config
    for k, v in json.loads(a.cfg).items(): _config.TABLES["gfx1151"]["CONV3D-WINO-HW-F4X3-" + k]["any"] = v
    _config._get_conv_config_cached.cache_clear()
if a.nocb:
    from core.inference.rocm_triton_conv3d import conv3d as M; pick = M._select_3x3x3_ncdhw_method; M._select_3x3x3_ncdhw_method = lambda *x, **k: {"winograd_hw_cblocked": "winograd_hw"}.get(pick(*x, **k), pick(*x, **k))
if a.noflat: R._picture_conv = lambda *x: False
n = 0 if a.make_ref else R.install(vae, logging.getLogger("bench"))
if a.rms:
    from core.inference import diffusion_vae_fused as F; F._ROCM_VAES = F._ROCM_VAES | {"AutoencoderKLWan"}; print("norms", F.install_rocm(vae, logging.getLogger("bench")), flush = True)
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None); times = []; T = {}
if a.prof:
    S = []
    def pre(m, x): sync(); S.append(time.time())
    def post(m, x, y):
        sync(); d = time.time() - S.pop(); q = type(m).__name__ + (" " + str(list(x[0].shape)) + " " + str(list(m.weight.shape)) if "onv" in type(m).__name__ else ""); c = T.setdefault(q, [0, 0.0]); c[0] += 1; c[1] += d
if a.pair:
    from core.inference.diffusion_vae_fused import wan_paired_decode as paired
with torch.inference_mode():
    for i in range(1 if a.make_ref else a.n):
        if i == 1 and dev == "cuda": torch.cuda.reset_peak_memory_stats(); R.reset_counts()
        if a.prof and i == a.n - 1: [(m.register_forward_pre_hook(pre), m.register_forward_hook(post)) for m in vae.decoder.modules() if not list(m.children())]
        sync(); t = time.time(); y = (paired(vae, z, False) if a.pair else vae.decode(z, return_dict = False))[0]; sync(); times.append(round(time.time() - t, 3))
y = y.float().cpu(); out = {"name": a.name, "convs": n, "first": times[0], "warm": times[1:], "counts": dict(R.COUNTS), "norm_counts": dict(F.ENGAGED) if a.rms else None, "winograd": R.winograd_enabled(), "strip": a.strip, "cfg": a.cfg}
if dev == "cuda": out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
if a.prof: out["prof"] = sorted(([k, c, round(s, 3)] for k, (c, s) in T.items()), key = lambda r: -r[2])
if a.make_ref: torch.save(y, a.make_ref)
if a.ref and os.path.exists(a.ref):
    d = (y.clamp(-1, 1) - torch.load(a.ref).clamp(-1, 1)).double().pow(2).mean((0, 1, 3, 4)); db = 10 * torch.log10(4 / d.clamp_min(1e-12)); out["psnr_mean"], out["psnr_worst"] = round(float(db.mean()), 2), round(float(db.min()), 2)
if a.png:
    from PIL import Image
    for i in (0, y.shape[2] // 2, y.shape[2] - 1): Image.fromarray(((y[0, :, i].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()).save(f"{a.png}_{i}.png")
json.dump(out, open(a.out, "w")); print("RESULT " + json.dumps({k: v for k, v in out.items() if k != "prof"}), flush = True)
for r in out.get("prof", [])[:25]: print("PROF", r, flush = True)
