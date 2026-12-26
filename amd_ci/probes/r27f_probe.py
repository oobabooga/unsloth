#!/usr/bin/env python3
"""The MiniMax-H3 video decoder with 1, 2, 3 and 4 tiles per call: are the pictures the same? Studio's own decoder code, real weights, two real clips. Head state only."""
import argparse, json, os, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--work", action = "store_true"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "rows": [], "error": None}; TINY = os.environ.get("R27F_TINY") == "1"
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
def read(f, w, h):
    import av, numpy as np
    with av.open(str(f)) as c: return np.stack([x.to_ndarray(format = "rgb24") for x in c.decode(video = 0)])
def write(f, v, cap = True):
    """Studio's own H.264 export. cap = False: without its rule that keeps the encoder off the AVX-512 code."""
    import av
    from core.inference import video_encode as E
    old = E.x264_options; E.x264_options = old if cap else dict
    with av.open(str(f), "w") as c:
        s = E.add_x264_stream(c, 24, v.shape[2], v.shape[1], reference = True); E.x264_options = old; q = E.x264_reformatter(av, reference = True)
        for x in v:
            for k in s.encode(E.x264_frame(av, x, reference = True, reformatter = q)): c.mux(k)
        for k in s.encode(): c.mux(k)
def diff(x, y):
    import numpy as np
    f = np.array([np.abs(i.astype(np.int16) - j).mean() for i, j in zip(x, y)]); return {"mean": round(float(f.mean()), 4), "max": int(max(np.abs(i.astype(np.int16) - j).max() for i, j in zip(x, y))), "frame0": round(float(f[0]), 4), "first_other_frame": int(np.argmax(f > 0)) if (f > 0).any() else None, "per_frame": [round(float(q), 3) for q in f]}
def work():
    import numpy as np, torch, diffusers, triton, logging
    logging.basicConfig(level = logging.INFO); sys.path.insert(0, os.getcwd())
    from core.inference import video_minimax_h3_vae as V, video_minimax_h3_vae_hosted as VH
    from huggingface_hub import hf_hub_download as get
    cfg = json.loads(Path(get("unsloth/MiniMax-H3", "vae/config.json", token = False)).read_text()); dev = "cpu" if TINY else "cuda"
    if TINY:
        torch.manual_seed(0); cfg.update(json.loads(os.environ["R27F_CFG"])); vae = diffusers.AutoencoderKLMiniMaxH3.from_config(cfg).to(torch.bfloat16).eval()
    else: vae = VH.load_h3_hosted_vae(get("unsloth/MiniMax-H3-GGUF", "vae/official/minimax_h3_video_vae_fp16.safetensors", token = False), cfg, torch.bfloat16, logging.getLogger()).to(dev)
    R["levers"] = list(V.apply_h3_vae_speedups(vae, speed_mode = "default", logger = logging.getLogger())); vae.enable_tiling()
    from core.inference import video_encode as E; import numpy; R["x264"] = {"options": E.x264_options(), "numpy": numpy.__version__, "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")}
    R["versions"] = {"torch": torch.__version__, "triton": triton.__version__, "diffusers": diffusers.__version__, "card": None if TINY else torch.cuda.get_device_name(0)}; save()
    NB = {"n": 0, "arm": None, "seen": []}; free = V._tile_batch_size
    def size(z):
        k = {"natural": free(z), "mixed": 4 if NB["n"] == 0 else 2}.get(NB["arm"]) or int(NB["arm"][0]); NB["n"] += 1; NB["seen"].append(k); return k
    V._tile_batch_size = size
    art = out.parent / "r27f"; art.mkdir(exist_ok = True)
    for clip in ("clip_a", "clip_b"):
        x = read(H / "r27f" / (clip + ".mp4"), 864, 480)
        if TINY: x = x[:20, :128, :160]
        n = len(x); t = torch.from_numpy(x).permute(3, 0, 1, 2)[None].float().div(127.5).sub(1).to(dev)
        with torch.no_grad(): z = vae.encode(t).latent_dist.mode()
        del t; got, enc = {}, {}
        for arm in ("4", "4 again", "natural", "3", "2", "1", "1 again", "mixed"):
            NB.update(n = 0, arm = arm, seen = []); t0 = time.time()
            with torch.no_grad(): v = vae.decode(z, return_dict = False)[0]
            v = v[0].float().add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy(); s = time.time() - t0; got[arm] = v[:n]
            f = art / f"{clip}_{arm.replace(' ', '_')}.mp4"; write(f, got[arm]); enc[arm] = read(f, 0, 0); r = {"clip": clip, "arm": arm, "s": round(s, 1), "tiles_per_call": NB["seen"], "frames": list(v.shape), "raw": diff(got["4"], got[arm]), "file": diff(enc["4"], enc[arm])}
            if arm in ("4", "1 again"): write(f.with_name("u.mp4"), got[arm], cap = False); u = read(f.with_name("u.mp4"), 0, 0); write(f.with_name("u.mp4"), got[arm], cap = False); r["uncapped_twice"] = diff(u, read(f.with_name("u.mp4"), 0, 0)); f.with_name("u.mp4").unlink()
            if arm == "4": r["to_source"] = diff(x, got[arm])["mean"]
            if arm == "1 again": r["raw_to_1"] = diff(got["1"], got[arm])["mean"]
            R["rows"].append(r); save(); print("ROW " + json.dumps({**r, "raw": {k: w for k, w in r["raw"].items() if k != "per_frame"}, "file": {k: w for k, w in r["file"].items() if k != "per_frame"}}), flush = True)
    R["done"] = True; save()
if a.work:
    try: work()
    except Exception: R["error"] = traceback.format_exc()[-2500:]; save(); print(R["error"])
    sys.stdout.flush(); os._exit(0)
if a.state != "head": R["note"] = "all work is in the head state"; save(); sys.exit(0)
import hubpin
W = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("TMPDIR") or "/tmp") / "r27f"; W.mkdir(parents = True, exist_ok = True); B = Path(os.path.abspath(a.checkout)) / "studio/backend"
e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), PYTHONUTF8 = "1", PYTHONPATH = str(B)); e.setdefault("HF_HOME", str(W / "hf"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "av"], env = e) if not TINY else None
try: rc = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--work", "--state", "head", "--out", str(out)], cwd = B, env = e, timeout = 1800).returncode
except subprocess.TimeoutExpired: rc = "1800 s over"
if not out.exists(): R["error"] = f"no result, rc {rc}"; save()
