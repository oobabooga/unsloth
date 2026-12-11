#!/usr/bin/env python3
"""Probe: Studio diffusion load + N renders in this (fresh) process for one state, counting how often
diffusion_memory._keep_groups_resident and (head) _resident_device_copy run, and how many copies took the
ROCm clone path. Observes only; judged by criteria/rocm_resident_copy.py.

  python rocm_resident_copy_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
IGNORE = ["*.png", "*.jpg", "variants/*"]
KEYS = ("diffusion.memory", "offload", "unified", "integrated", "resident", "policy", "placement", "plan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="unsloth/flux-3-image-klein")
    ap.add_argument("--renders", type=int, default=2)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    backend = checkout / "studio" / "backend"
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "rrc_work"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(work / "hf")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    obs: dict = {"state": a.state, "model": a.model, "platform": sys.platform, "checkout": str(checkout)}

    def save():
        out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")

    save()
    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        props = torch.cuda.get_device_properties(0)
        obs["gpu"] = torch.cuda.get_device_name(0)
        obs["arch"] = getattr(props, "gcnArchName", None)
        obs["is_integrated"] = bool(getattr(props, "integrated", False) or getattr(props, "is_integrated", False))
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
        save()
        return 0

    # Download first (the base state pays it; head reuses the cache), so load seconds exclude the download.
    from huggingface_hub import snapshot_download
    t = time.time()
    for i in range(6):
        try:
            snapshot_download(a.model, ignore_patterns=IGNORE, token=False, max_workers=8)
            break
        except Exception as exc:  # noqa: BLE001
            obs.setdefault("fetch_retries", []).append(repr(exc)[:300])
            time.sleep(20)
    else:
        obs["driver_error"] = "fetch failed"
        save()
        return 0
    obs["fetch_s"] = round(time.time() - t, 1)
    save()

    import logging
    logpath = out.parent / f"rrc_{a.state}.log"
    fh = logging.FileHandler(logpath, encoding="utf-8")
    fh.setFormatter(logging.Formatter("LOG %(name)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)
    logging.getLogger().setLevel(logging.INFO)

    sys.path.insert(0, str(backend))
    os.chdir(backend)
    import core.inference.diffusion_memory as dm
    obs["dm_file"] = dm.__file__
    obs["has_resident_device_copy"] = hasattr(dm, "_resident_device_copy")
    try:
        obs["memory_reading"] = list(dm._cuda_memory_reading("cuda"))
    except Exception as exc:  # noqa: BLE001
        obs["memory_reading"] = "err: " + repr(exc)[:200]
    eng = {"keep_calls": 0, "keep_mib": 0, "resident_copies": 0, "clones": 0, "clone_bytes": 0}
    o_keep = dm._keep_groups_resident

    def keep(*args, **kw):
        eng["keep_calls"] += 1
        r = o_keep(*args, **kw)
        try:
            eng["keep_mib"] += int(r or 0)
        except Exception:  # noqa: BLE001
            pass
        return r

    dm._keep_groups_resident = keep
    if hasattr(dm, "_resident_device_copy"):
        o_rdc = dm._resident_device_copy
        o_staged = dm._resident_copy_staged
        cur = {"src": None}

        def rdc(src, device):
            eng["resident_copies"] += 1
            cur["src"] = src
            try:
                return o_rdc(src, device)
            finally:
                cur["src"] = None

        def staged():
            r = o_staged()
            # Only reached once the pageable plain-CPU-tensor conditions hold (short circuit): True = clone path.
            if r:
                eng["clones"] += 1
                s = cur["src"]
                if s is not None:
                    eng["clone_bytes"] += int(s.numel() * s.element_size())
            return r

        dm._resident_device_copy = rdc
        dm._resident_copy_staged = staged
    obs["eng"] = eng
    obs["renders"] = []
    try:
        from core.inference.diffusion import DiffusionBackend
        engine = DiffusionBackend()
        t0 = time.time()
        engine.begin_load(a.model, local_files_only=False)
        while True:
            p = engine.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                obs["load_error"] = str(p.get("error"))[:2000]
                save()
                return 0
            if time.time() - t0 > 3600:
                obs["load_error"] = "load timeout 3600 s"
                save()
                return 0
            time.sleep(0.5)
        obs["load_s"] = round(time.time() - t0, 2)
        obs["eng_after_load"] = dict(eng)
        save()
        import numpy as np
        for i in range(a.renders):
            t1 = time.time()
            rec = {"i": i, "seed": 1234 + i}
            try:
                res = engine.generate(prompt="a red fox on a snowy hill at dawn, photo", seed=1234 + i,
                                      width=1024, height=1024)
                rec["s"] = round(time.time() - t1, 2)
                img = res["images"][0] if isinstance(res, dict) else res
                if isinstance(img, str):
                    import base64
                    import io
                    from PIL import Image
                    img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
                arr = np.asarray(img.convert("RGB"))
                rec["shape"] = list(arr.shape)
                rec["sha"] = hashlib.sha256(arr.tobytes()).hexdigest()
                rec["mean"] = float(arr.mean())
            except Exception as exc:  # noqa: BLE001
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
                rec["tb"] = traceback.format_exc()[-2000:]
            rec["eng"] = dict(eng)
            obs["renders"].append(rec)
            save()
            if "error" in rec:
                break
    except Exception as exc:  # noqa: BLE001
        obs["driver_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        obs["tb"] = traceback.format_exc()[-3000:]
    ok = [r["s"] for r in obs["renders"] if "s" in r]
    obs["s_per_img"] = ok
    try:
        lines = logpath.read_text(encoding="utf-8", errors="replace").splitlines()
        obs["log_hits"] = [x[:500] for x in lines if any(k in x for k in KEYS)][:120]
    except Exception:  # noqa: BLE001
        pass
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
