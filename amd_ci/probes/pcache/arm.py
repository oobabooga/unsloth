#!/usr/bin/env python3
"""One fresh Studio process: int8 load of a diffusion repo + one seeded 1024x1024 render, recording the three ROCm
load probes (regional compile, SDPA children, RDNA W8A8 parity): how often each really ran and for how long, the
"from the probe cache" / "stored verdict" log lines, and (trees that have it) each probe-cache namespace's key
fingerprint. Writes <out>/<tag>/record.json and pixels.npy.

  python arm.py --root <tree>/studio/backend --model unsloth/flux-3-image-klein --tag H_P1 --out DIR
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
ap.add_argument("--load", default = '{"transformer_quant": "int8"}')
ap.add_argument("--no-render", action = "store_true")
ap.add_argument("--seed", type = int, default = 1234)
ap.add_argument("--load-timeout", type = int, default = 3600)
a = ap.parse_args()

root = os.path.realpath(a.root)
out = os.path.join(a.out, a.tag)
os.makedirs(out, exist_ok = True)
rec: dict = {"tag": a.tag, "root": root, "model": a.model, "probes": {}, "verdict": "error",
             "studio_home": os.environ.get("UNSLOTH_STUDIO_HOME")}


def save():
    with open(os.path.join(out, "record.json"), "w", encoding = "utf-8") as fh:
        json.dump(rec, fh, indent = 1, default = str)


sys.path.insert(0, root)
os.chdir(root)
save()
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import core.inference.diffusion_attention as da  # noqa: E402
import core.inference.diffusion_native_w8a8_rdna as dr  # noqa: E402
import core.inference.diffusion_rocm_compile as dc  # noqa: E402

rec["own_tree"] = all(os.path.realpath(m.__file__).startswith(root + os.sep) for m in (da, dr, dc))
rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if rec["gpu"] else None
rec["torch"] = torch.__version__
rec["has_cache_module"] = hasattr(dc, "_namespace")


def wrap(mod, name, label):
    real = getattr(mod, name)
    rec["probes"][label] = {"runs": 0, "seconds": 0.0, "results": []}

    def run(*args, **kwargs):
        t = time.perf_counter()
        try:
            res = real(*args, **kwargs)
        finally:
            dt = time.perf_counter() - t
            p = rec["probes"][label]
            p["runs"] += 1
            p["seconds"] = round(p["seconds"] + dt, 2)
        p["results"].append(str(res)[:300])
        print(f"PCACHE_PROBE_RAN {label} {dt:.2f}s {str(res)[:200]}", flush = True)
        return res

    setattr(mod, name, run)


wrap(dc, "_probe", "compile")
wrap(dr, "_probe", "w8a8_parity")
wrap(da, "_run_rocm_sdpa_children", "sdpa_children")


def fingerprints() -> dict:
    """Each probe-cache namespace's (key, fingerprint) per card, from the module stores (head tree only)."""
    res = {}
    for label, mod, attr in (("compile", dc, "_STORE"), ("w8a8_parity", dr, "_PARITY_STORE"),
                             ("sdpa_children", da, "_SDPA_CHILD_STORE")):
        store = getattr(mod, attr, None)
        ns = store[0] if store else None
        if ns is None:
            res[label] = None
            continue
        res[label] = {card: {"key": v[0], "fingerprint": v[1], "decisions": v[2]}
                      for (_path, card), v in getattr(ns, "_tables", {}).items()}
    try:
        from utils.paths.storage_roots import cache_root

        cdir = cache_root()
        res["_cache_dir"] = str(cdir)
        res["_files"] = sorted(p.name for p in cdir.glob("diffusion_*.json")) if cdir.is_dir() else []
    except Exception as exc:  # noqa: BLE001
        res["_cache_dir_error"] = repr(exc)[:200]
    return res


rec["files_before"] = fingerprints().get("_files")
from core.inference.diffusion import DiffusionBackend  # noqa: E402

eng = DiffusionBackend()
t0 = time.time()
eng.begin_load(a.model, **json.loads(a.load))
last = 0.0
while True:
    p = eng.load_progress() or {}
    if p.get("phase") == "ready":
        break
    if p.get("phase") == "error":
        rec["error"] = f"load failed: {p.get('error')}"[:3000]
        print("PCACHE_LOAD_ERROR", rec["error"], flush = True)
        save()
        os._exit(3)
    if time.time() - last > 30:
        last = time.time()
        print("PCACHE_LOADING", round(time.time() - t0), json.dumps(p, default = str)[:300], flush = True)
    if time.time() - t0 > a.load_timeout:
        rec["error"] = "load timeout"
        save()
        os._exit(3)
    time.sleep(0.25)
rec["load_s"] = round(time.time() - t0, 2)
st = eng.status()
rec["status"] = {k: st.get(k) for k in ("family", "repo_id", "transformer_quant", "text_encoder_quant", "speed_mode",
                                        "offload_policy", "attention_backend", "compile", "native_int8") if k in st}
print("PCACHE_LOADED", a.tag, json.dumps({"load_s": rec["load_s"], **rec["status"]}, default = str), flush = True)
save()
if not a.no_render:
    try:
        from routes.inference import _image_generation_defaults

        steps, guidance = _image_generation_defaults(st)
        rec["steps"], rec["guidance"] = steps, guidance
        torch.cuda.synchronize()
        t = time.perf_counter()
        res = eng.generate(prompt = "a lighthouse on a rocky cliff at sunset, oil painting", seed = a.seed,
                           width = 1024, height = 1024, steps = steps, guidance = guidance, live_preview = False)
        torch.cuda.synchronize()
        rec["render_s"] = round(time.perf_counter() - t, 2)
        img = res["images"][0]
        if not hasattr(img, "save"):
            img = Image.open(io.BytesIO(base64.b64decode(str(img).split(",", 1)[-1])))
        arr = np.asarray(img.convert("RGB"))
        rec["pixel_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
        np.save(os.path.join(out, "pixels.npy"), arr)
        print("PCACHE_RENDER", a.tag, rec["render_s"], rec["pixel_sha256"], flush = True)
    except Exception as exc:  # noqa: BLE001
        import traceback

        rec["error"] = f"render failed: {exc!r}"[:1000]
        rec["traceback"] = traceback.format_exc()[-3000:]
        rec["fingerprints"] = fingerprints()
        save()
        os._exit(4)
rec["fingerprints"] = fingerprints()
rec["verdict"] = "ok"
save()
print("PCACHE_RESULT", json.dumps({k: v for k, v in rec.items() if k != "fingerprints"}, default = str)[:2000],
      flush = True)
os._exit(0)
