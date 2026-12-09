#!/usr/bin/env python3
"""One fresh Studio process: load a diffusion repo with Studio defaults, one seeded 1024x1024 render.

Times every core.inference.diffusion_memory._keep_groups_resident call (MiB kept, seconds), counts resident readahead
engagements (start_resident_readahead returning a handle; the module exists only in the head tree), records load
seconds, render seconds and the sha256 of the RGB pixel bytes. Writes <out>/<tag>/record.json and pixels.npy.

  python arm.py --root <tree>/studio/backend --model unsloth/flux-3-image-klein --tag B1 --out DIR
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--root", required = True)
ap.add_argument("--model", required = True)
ap.add_argument("--tag", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--no-render", action = "store_true")
ap.add_argument("--seed", type = int, default = 1234)
ap.add_argument("--load-timeout", type = int, default = 3600)
a = ap.parse_args()

root = os.path.realpath(a.root)
out = os.path.join(a.out, a.tag)
os.makedirs(out, exist_ok = True)
rec: dict = {"tag": a.tag, "root": root, "model": a.model, "kgr": [], "readahead": [], "verdict": "error"}


def save():
    with open(os.path.join(out, "record.json"), "w", encoding = "utf-8") as fh:
        json.dump(rec, fh, indent = 1, default = str)


def meminfo() -> dict:
    res = {}
    with open("/proc/meminfo", encoding = "utf-8") as fh:
        for line in fh:
            k, v = line.split(":", 1)
            res[k] = int(v.split()[0]) // 1024
    return res


sys.path.insert(0, root)
os.chdir(root)
save()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import core.inference.diffusion_memory as dm  # noqa: E402

rec["dm_file"] = os.path.realpath(dm.__file__)
rec["own_tree"] = rec["dm_file"].startswith(root + os.sep)
rec["readahead_module"] = os.path.exists(os.path.join(root, "core", "inference", "diffusion_resident_readahead.py"))
rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if rec["gpu"] else None
rec["torch"] = torch.__version__
rec["mem_start"] = {k: meminfo().get(k) for k in ("MemTotal", "MemAvailable", "Cached")}
t_start = time.time()

real_kgr = dm._keep_groups_resident


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(module, room_mib, device, *args, **kwargs):
    _sync()
    t = time.perf_counter()
    kept = real_kgr(module, room_mib, device, *args, **kwargs)
    _sync()
    dt = time.perf_counter() - t
    row = {"module": type(module).__name__, "kept_mib": kept, "s": round(dt, 3),
           "mb_per_s": round(kept * 1.048576 / dt, 1) if dt > 0 and kept else None,
           "at_s": round(time.time() - t_start, 1)}
    rec["kgr"].append(row)
    print("RRA_KGR", json.dumps(row), flush = True)
    return kept


dm._keep_groups_resident = timed

if rec["readahead_module"]:
    import core.inference.diffusion_resident_readahead as ra

    real_start, real_finish = ra.start_resident_readahead, ra.finish_resident_readahead

    def start(sources, device, logger = None):
        h = real_start(sources, device, logger)
        row = {"engaged": h is not None, "at_s": round(time.time() - t_start, 1)}
        if h is not None:
            row["total_mib"] = getattr(h, "total", 0) >> 20
        rec["readahead"].append(row)
        print("RRA_READAHEAD_START", json.dumps(row), flush = True)
        return h

    def finish(handle, logger = None):
        real_finish(handle, logger)
        if handle is not None:
            row = {"read_mib": getattr(handle, "read_bytes", 0) >> 20,
                   "cached_mib": getattr(handle, "cached_bytes", 0) >> 20,
                   "total_mib": getattr(handle, "total", 0) >> 20, "elapsed_s": round(getattr(handle, "elapsed", 0), 2)}
            rec["readahead"].append({"finish": row})
            print("RRA_READAHEAD_FINISH", json.dumps(row), flush = True)

    ra.start_resident_readahead = start
    ra.finish_resident_readahead = finish

from core.inference.diffusion import DiffusionBackend  # noqa: E402

eng = DiffusionBackend()
t0 = time.time()
eng.begin_load(a.model)
last = 0.0
while True:
    p = eng.load_progress() or {}
    if p.get("phase") == "ready":
        break
    if p.get("phase") == "error":
        rec["error"] = f"load failed: {p.get('error')}"[:3000]
        print("RRA_LOAD_ERROR", rec["error"], flush = True)
        save()
        os._exit(3)
    if time.time() - last > 30:
        last = time.time()
        print("RRA_LOADING", round(time.time() - t0), json.dumps(p, default = str)[:300], flush = True)
    if time.time() - t0 > a.load_timeout:
        rec["error"] = "load timeout"
        save()
        os._exit(3)
    time.sleep(0.25)
rec["load_s"] = round(time.time() - t0, 2)
st = eng.status()
rec["status"] = {k: st.get(k) for k in ("family", "repo_id", "transformer_quant", "text_encoder_quant", "speed_mode",
                                        "offload_policy", "memory_mode", "attention_backend") if k in st}
rec["mem_loaded"] = {k: meminfo().get(k) for k in ("MemAvailable", "Cached")}
print("RRA_LOADED", a.tag, json.dumps({"load_s": rec["load_s"], **rec["status"]}, default = str), flush = True)
save()
if not a.no_render:
    try:
        from routes.inference import _image_generation_defaults

        steps, guidance = _image_generation_defaults(st)
        rec["steps"], rec["guidance"] = steps, guidance
        _sync()
        t = time.perf_counter()
        res = eng.generate(prompt = "a lighthouse on a rocky cliff at sunset, oil painting", seed = a.seed,
                           width = 1024, height = 1024, steps = steps, guidance = guidance, live_preview = False)
        _sync()
        rec["render_s"] = round(time.perf_counter() - t, 2)
        img = res["images"][0]
        if not hasattr(img, "save"):
            img = Image.open(io.BytesIO(base64.b64decode(str(img).split(",", 1)[-1])))
        arr = np.asarray(img.convert("RGB"))
        rec["shape"] = list(arr.shape)
        rec["pixel_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
        np.save(os.path.join(out, "pixels.npy"), arr)
        img.convert("RGB").resize((256, 256)).save(os.path.join(out, "thumb.jpg"), quality = 85)
        print("RRA_RENDER", a.tag, rec["render_s"], rec["pixel_sha256"], flush = True)
    except Exception as exc:  # noqa: BLE001
        import traceback

        rec["error"] = f"render failed: {exc!r}"[:1000]
        rec["traceback"] = traceback.format_exc()[-3000:]
        save()
        os._exit(4)
rec["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2) if torch.cuda.is_available() else None
rec["verdict"] = "ok"
save()
print("RRA_RESULT", json.dumps({k: v for k, v in rec.items() if k not in ("kgr",)}, default = str)[:2000], flush = True)
os._exit(0)
