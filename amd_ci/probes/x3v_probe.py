#!/usr/bin/env python3
"""Radeon 8060S (Linux): the LTX-2.5 video decoder alone, 1280x704 x 121 frames, with a set amount of free memory."""
import argparse, gc, json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "x3v"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--free", default = "16000,14600,13500,12900"); p.add_argument("--lim", type = float, default = 40)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "rows": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "x3v"; tmp.mkdir(parents = True, exist_ok = True)
os.environ.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_STUDIO_HOME = str(tmp / "studio"), MIOPEN_SEARCH_CUTOFF = "1")
import faulthandler; faulthandler.dump_traceback_later(600, repeat = True)
sys.path.insert(0, str(Path(os.path.abspath(a.checkout)) / "studio" / "backend"))
try:
    os.environ["HF_ENDPOINT"] = os.environ.get("R33_HUB") or hubpin.start()
    import logging, types, torch
    from huggingface_hub import snapshot_download
    from diffusers import AutoencoderKLLTX2Video
    from core.inference import video_ltx2_vae_tiles as T, video_vae_untiled as U
    from core.inference.diffusion_vae_noclone import install_on_pipe
    log = logging.getLogger("x3v"); logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "%(asctime)s %(name)s %(message)s")
    from core.inference.diffusion_rocm_miopen_db import seed_process; r["db"] = str(seed_process(logger = log)); r["cutoff"] = os.environ.get("MIOPEN_SEARCH_CUTOFF")
    d = snapshot_download("unsloth/LTX-2.5-FP8", allow_patterns = ["vae/*"]); dev = torch.device("cuda", 0)
    vae = AutoencoderKLLTX2Video.from_pretrained(d, subfolder = "vae", torch_dtype = torch.bfloat16).to(dev).eval(); vae.enable_tiling()
    pipe = types.SimpleNamespace(vae = vae, components = {"vae": vae}); setattr(vae, U.TIGHT_POOL_ATTR, True); setattr(vae, U.TIGHT_TILES_ATTR, False)
    r["wide_tiles"] = T.install(vae, log); r["untiled"] = U.install_untiled_decode(pipe, "ltx-2.5", logger = log); install_on_pipe(pipe, log)
    tiles = []; real_shape = T._plan_shape
    def shape(*x, **k): v = real_shape(*x, **k); tiles.append(list(v[0])); return v
    T._plan_shape = shape
    on_rocm = U._on_rocm; r["on_rocm"] = on_rocm(dev); M = 1 << 20
    total = torch.cuda.mem_get_info(dev); r.update(torch = torch.__version__, gpu = torch.cuda.get_device_name(0), total_mib = total[1] // M, free_mib = total[0] // M, ram = open("/proc/meminfo").read().split("\n")[:3]); print(json.dumps(r), flush = True)
    z = torch.randn(1, 128, 16, 22, 40, generator = torch.Generator().manual_seed(3)).to(dev, torch.bfloat16); hold = []
    def room(mib):
        gc.collect(); torch.cuda.empty_cache()
        while (over := U.decode_free_bytes(dev, log) // M - mib) > 64:
            hold.append(torch.zeros(min(over, 2048) * M, dtype = torch.uint8, device = dev))
        return U.decode_free_bytes(dev, log) // M
    def swap(): return sum(int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout")))
    def one(arm, want):
        U._on_rocm = on_rocm if arm == "tiles" else (lambda device: False)
        x = {"arm": arm, "free": room(want)}; tiles.clear(); s0 = dict(vae._unsloth_untiled_stats); sw = swap(); torch.cuda.reset_peak_memory_stats(dev); base = torch.cuda.memory_reserved(dev); t = time.time()
        try:
            with torch.inference_mode(): v = vae.decode(z, return_dict = False)[0]
            torch.cuda.synchronize(); x["s"] = round(time.time() - t, 2); x["shape"] = list(v.shape); x["mean"] = round(float(v.float().mean()), 5); del v
        except Exception as e: x["error"] = repr(e)[:400]
        x["peak"] = (torch.cuda.max_memory_reserved(dev) - base) // M; x["inner"] = list(tiles); x["oom"] = vae._unsloth_untiled_stats["oom_fallback"] - s0["oom_fallback"]; x["swapped_pages"] = swap() - sw; r["rows"].append(x); print(json.dumps(x), flush = True); save()
    one("whole", 40000); one("whole", 40000)
    if r["rows"][0].get("s", 999) > 400: raise RuntimeError("the decode with plenty of memory is not Studio's: no comparison")
    for want in map(int, a.free.split(",")):
        for arm in ("whole", "tiles", "tiles", "whole"):
            if (time.time() - T0) / 60 > a.lim: r["cut"] = True; break
            one(arm, want)
except Exception as e:
    import traceback; traceback.print_exc(); r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("DONE", r["min"], flush = True)
