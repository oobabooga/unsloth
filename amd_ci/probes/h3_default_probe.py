#!/usr/bin/env python3
"""Which MiniMax-H3 GGUF Studio picks on this real Radeon, with the PC's own RAM and with 62 / 48 GiB of it."""
import argparse, asyncio, json, os, sys, time, traceback
ap = argparse.ArgumentParser()
ap.add_argument("--checkout", "--repo-dir", dest="checkout", default=None)
ap.add_argument("--out", required=True)
a, _ = ap.parse_known_args()
root = a.checkout or os.getcwd()
sys.path.insert(0, os.path.join(root, "studio", "backend"))
REPO = "unsloth/MiniMax-H3-GGUF"
o = {"root": root}
try:
    import torch
    o["hip"] = getattr(torch.version, "hip", None)
    o["gpu"] = torch.cuda.is_available()
    import core.inference.video_gguf_default as gd
    from core.inference.diffusion_device import resolve_diffusion_device_target
    from core.inference.host_pinning import device_integrated_status
    from utils import host_memory
    from hub.services.models.gguf_variants import get_gguf_variants_response
    o["file"] = gd.__file__
    o["backend"] = resolve_diffusion_device_target().backend
    o["shares_ram"] = device_integrated_status()
    o["ram_gib"] = (host_memory.host_ram_capacity_mib() or 0) / 1024
    real = host_memory.host_ram_capacity_mib
    def picks():
        t = time.perf_counter()
        listed = asyncio.run(get_gguf_variants_response(REPO))
        row = next(v.filename for v in listed.variants if v.quant == listed.default_variant)
        return {"load": gd.resolve_default_video_gguf(REPO), "page": row, "s": round(time.perf_counter() - t, 2)}
    o["own_ram"] = picks()
    for gib in (62, 48):
        host_memory.host_ram_capacity_mib = lambda gib=gib: gib * 1024
        o[f"ram_{gib}"] = picks()
    host_memory.host_ram_capacity_mib = real
except Exception:
    o["error"] = traceback.format_exc()[-1500:]
json.dump(o, open(a.out, "w"), indent=1)
print(json.dumps(o))
