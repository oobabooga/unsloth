"""The MiniMax-H3 video decoder of the patched tree, its new parts on and off, two stored latents. argv: BACKEND_DIR OUT_JSON"""
import json, logging, os, subprocess, sys, time, traceback
from pathlib import Path
sys.path.insert(0, sys.argv[1]); OUT = Path(sys.argv[2]); HERE = Path(__file__).resolve().parent; logging.basicConfig(level = logging.INFO); T0 = time.time()
import torch
from core.inference import diffusion_int8_attention as IA, rocm_card_room as RC, video_minimax_h3_vae as H
from core.inference.video_minimax_h3 import H3_COMPONENT_REPO, H3_VIDEO_VAE
from core.inference.video_minimax_h3_vae_hosted import load_h3_hosted_vae
from huggingface_hub import hf_hub_download
torch.set_grad_enabled(False); dev = torch.device("cuda", 0); log = logging.getLogger("r27m"); sync = torch.cuda.synchronize
R = {"versions": [torch.__version__, torch.version.hip, sys.platform], "chunk": {}, "full": {}, "same": {}, "errors": {}}; OUT.parent.mkdir(parents = True, exist_ok = True); save = lambda: OUT.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
cfg = json.load(open(hf_hub_download("MiniMaxAI/MiniMax-H3", "vae/config.json", token = False))); v = load_h3_hosted_vae(hf_hub_download(H3_COMPONENT_REPO, H3_VIDEO_VAE, token = False), cfg, torch.bfloat16, logger = log)
R["padded"] = H.place_rocm_decoder_pitch(v, dev, speed_mode = "default", logger = log); v = v.to(dev); v.enable_tiling(); R["levers"] = H.apply_h3_vae_speedups(v, speed_mode = "default", logger = log); d = v.decoder; save()
Z = {n: torch.load(HERE / f"{n}.pt").to(dev) for n in ("space", "bunny")}; ARMS = {"main": (4, 0, 0), "one": (1, 0, 0), "one bias": (1, 1, 0), "patch": (0, 1, 1), "four bias attn8": (4, 1, 1)}
def arm(n):
    t, d._unsloth_late_bias, d._unsloth_int8_attention = ARMS[n]; os.environ.pop(H.H3_VAE_TILE_BATCH_ENV, None)
    if t: os.environ[H.H3_VAE_TILE_BATCH_ENV] = str(t)
def timed(f): sync(); t = time.perf_counter(); o = f(); sync(); return o, time.perf_counter() - t
ch = lambda: v._decode_clip(Z["space"][:, :, 5:12].to(torch.bfloat16))
for r in range(4):
    for n in (list(ARMS) if r % 2 else list(ARMS)[::-1]):
        arm(n); t = timed(ch)[1]
        if r: R["chunk"].setdefault(n, []).append(round(t, 3))
    save()
# with little free memory reported: main changes its tiles per call, the patch does not
real, ONE = RC.mem_get_info, H._ONE_TILE_ARCHS
for n in ("main", "patch"):
    arm(n); os.environ.pop(H.H3_VAE_TILE_BATCH_ENV, None); H._ONE_TILE_ARCHS = ONE if n == "patch" else frozenset(); a = ch(); b = ch(); RC.mem_get_info = lambda _d: (600 << 20, 96 << 30); k = H._tile_batch_size(Z["space"]); c = ch(); RC.mem_get_info = real
    R["same"][n] = {"repeat": bool(torch.equal(a, b)), "little memory": bool(torch.equal(a, c)), "tiles then": k, "tiles now": H._tile_batch_size(Z["space"]), "max difference": float((a - c).abs().max())}
H._ONE_TILE_ARCHS = ONE; save(); LP = None
try:
    D = str(OUT.parent / "lp"); subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", D, "lpips"], capture_output = True, timeout = 200, check = True); sys.path.append(D); import lpips; LP = lpips.LPIPS(net = "alex", verbose = False).to(dev).eval()
except Exception as e: R["errors"]["lpips"] = repr(e)[:300]  # noqa: BLE001
MEAN, STD = (torch.tensor(x, device = dev).view(3, 1, 1, 1) for x in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))); u8 = lambda o: ((o[0].float() * STD + MEAN).clamp(0, 1) * 255).round()
ref = {}
for c, n in (("space", "main"), ("space", "patch"), ("bunny", "patch"), ("bunny", "main"), ("space", "patch"), ("space", "main"), ("bunny", "main"), ("bunny", "patch")):
    try:
        arm(n); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m = torch.cuda.memory_allocated(); a0 = IA.STATS["triton"]; o, t = timed(lambda: v.decode(Z[c], return_dict = False)[0]); f = u8(o)
        q = {"s": round(t, 2), "peak": round((torch.cuda.max_memory_allocated() - m) / 2**30, 2), "int8 attention calls": IA.STATS["triton"] - a0, "finite": bool(torch.isfinite(o).all())}; R["full"].setdefault(c + " " + n, []).append(q); del o
        if (c, n) in ref: q["same as the first"] = bool(torch.equal(ref[(c, n)], f.to(torch.uint8)))
        ref[(c, n)] = f.to(torch.uint8)
        if (c, "main") in ref and (c, "patch") in ref and c not in R:
            x, y = (ref[(c, k)].float() for k in ("main", "patch")); g = (x - y).abs(); R[c] = {"max": int(g.max()), "mean": round(float(g.mean()), 4), "psnr": round(float((10 * torch.log10(255**2 / (g**2).mean((0, 2, 3)).clamp(min = 1e-9))).mean()), 2)}
            if LP is not None: i = range(0, x.shape[1], 4); l = [float(LP(x[:, j][None] / 127.5 - 1, y[:, j][None] / 127.5 - 1)) for j in i]; R[c].update({"lpips": round(sum(l) / len(l), 6), "lpips worst": round(max(l), 6)})
    except Exception as e: R["errors"][c + n] = traceback.format_exc()[-600:]  # noqa: BLE001
    save()
R["done"] = len(R["full"]) == 4; R["s"] = round(time.time() - T0); save(); print(json.dumps(R, default = str))
