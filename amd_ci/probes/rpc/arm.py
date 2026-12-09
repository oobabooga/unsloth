#!/usr/bin/env python3
"""One fresh process: load a diffusion repo through Studio's DiffusionBackend at its defaults, render one image
(fixed prompt + seed), save the PNG + sha256, and list the probe cache files in cache_root. Writes record.json.

  python arm.py --root STUDIO_BACKEND --model REPO --tag T --out DIR [--width 512 --height 512]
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

PROMPT = "a red fox sitting in fresh snow at dawn, soft golden light, highly detailed fur"
SEED = 20261208
PAT = ("regional compile probe", "stored verdict", "from the probe cache", "ROCm SDPA", "int8 W8A8 on", "probe cache")


def cache_files(root: Path) -> dict:
    out = {}
    try:
        from utils.paths.storage_roots import cache_root
        cdir = Path(cache_root())
    except Exception as exc:  # noqa: BLE001
        return {"_error": repr(exc)[:300]}
    out["_dir"] = str(cdir)
    for p in sorted(cdir.glob("diffusion_*.json")) if cdir.is_dir() else []:
        try:
            out[p.name] = json.loads(p.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            out[p.name] = {"_unreadable": repr(exc)[:200]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--model", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--width", type = int, default = 512)
    ap.add_argument("--height", type = int, default = 512)
    ap.add_argument("--load", default = "{}")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents = True, exist_ok = True)
    rec: dict = {"tag": a.tag, "model": a.model, "verdict": "running", "log_lines": [],
                 "env": {k: os.environ.get(k) for k in ("UNSLOTH_STUDIO_HOME", "TORCHINDUCTOR_CACHE_DIR",
                                                        "TRITON_CACHE_DIR", "HF_HOME")}}
    recp = out / f"{a.tag}.record.json"

    def save():
        recp.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sys.path.insert(0, str(Path(a.root).resolve()))
    t_start = time.perf_counter()
    try:
        import logging

        import torch

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")

        class H(logging.Handler):
            def emit(self, record):
                try:
                    msg = record.getMessage()
                except Exception:  # noqa: BLE001
                    return
                if any(x in msg for x in PAT):
                    rec["log_lines"].append(f"{record.name}: {msg}"[:800])

        logging.getLogger().addHandler(H())
        rec["cache_before"] = cache_files(Path(a.root))
        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        rec["compile_probe_calls"] = []
        try:
            from core.inference import diffusion_rocm_compile as RC
            _p0, _q0 = RC._probe, RC.rocm_block_compile_probe

            def _probe_t(*x, **k):
                t = time.perf_counter()
                r = _p0(*x, **k)
                rec["compile_probe_calls"].append({"fn": "_probe", "s": round(time.perf_counter() - t, 2), "res": list(r)})
                return r

            def _outer_t(*x, **k):
                t = time.perf_counter()
                r = _q0(*x, **k)
                rec["compile_probe_calls"].append({"fn": "rocm_block_compile_probe", "s": round(time.perf_counter() - t, 3),
                                                   "res": list(r)})
                return r

            RC._probe, RC.rocm_block_compile_probe = _probe_t, _outer_t
        except Exception as exc:  # noqa: BLE001
            rec["compile_wrap_error"] = repr(exc)[:300]
        from core.inference.diffusion import DiffusionBackend

        engine = DiffusionBackend()
        t0 = time.perf_counter()
        engine.begin_load(a.model, local_files_only = False, **json.loads(a.load))
        deadline = time.time() + 5400
        while True:
            p = engine.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        torch.cuda.synchronize()
        rec["load_s"] = round(time.perf_counter() - t0, 2)
        st = engine.status() or {}
        rec["status"] = {k: st.get(k) for k in (
            "repo_id", "family", "attention_backend", "transformer_quant", "text_encoder_quant", "speed_mode",
            "memory_mode", "speed_optims", "generation_defaults", "dtype", "compiled", "compile")}
        rec["cache_after_load"] = cache_files(Path(a.root))
        save()
        dfl = st.get("generation_defaults") or {}
        params = dict(width = a.width, height = a.height, steps = dfl.get("steps", 9),
                      guidance = dfl.get("guidance", 0.0))
        rec["params"] = params
        t1 = time.perf_counter()
        res = engine.generate(prompt = PROMPT, seed = SEED, **params)
        torch.cuda.synchronize()
        rec["render_s"] = round(time.perf_counter() - t1, 2)
        img = res["images"][0]
        if isinstance(img, str):
            import base64
            import io

            from PIL import Image
            img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
        png = out / f"{a.tag}.png"
        img.save(png)
        rec["png_sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
        import numpy as np
        rec["pixel_sha256"] = hashlib.sha256(np.ascontiguousarray(np.asarray(img.convert("RGB"))).tobytes()).hexdigest()
        rec["size"] = list(img.size)
        rec["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:2000]
        rec["traceback"] = traceback.format_exc()[-6000:]
        print(rec["traceback"], flush = True)
    try:
        rec["cache_after"] = cache_files(Path(a.root))
    except Exception:  # noqa: BLE001
        pass
    rec["process_s"] = round(time.perf_counter() - t_start, 2)
    save()
    print("ARM_DONE", a.tag, rec["verdict"], flush = True)
    sys.stdout.flush()
    os._exit(0 if rec["verdict"] == "ok" else 3)


if __name__ == "__main__":
    main()
