#!/usr/bin/env python3
"""One FLUX.2 klein 4B load through Studio's real image route (cwd = studio/backend). --render: 512 px, 4 steps, fixed
seed, PNG written to --png. Prints READY / RESULT / FAILED json lines on stdout."""
import argparse, hashlib, io, json, os, sys, traceback

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.getcwd())
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default = "unsloth/FLUX.2-klein-4B")
ap.add_argument("--render", action = "store_true")
ap.add_argument("--png", default = None)
a = ap.parse_args()


def say(tag, obj):
    print(tag + " " + json.dumps(obj, default = str), flush = True)


import time  # noqa: E402

try:
    from core.inference import diffusion as dmod
    from core.inference.diffusion import get_diffusion_backend, resolve_model_kind
    from core.inference.diffusion_engine_router import begin_load_on, select_and_activate_engine
    from core.inference import safetensors_pread as sp

    backend = get_diffusion_backend()
    kind = resolve_model_kind(None)
    fam = backend.validate_load_request(a.repo, gguf_filename = None, family_override = None, model_kind = kind, base_repo = None)
    engine = select_and_activate_engine(fam, model_kind = kind)
    info = {"tree": os.path.realpath(dmod.__file__), "family": getattr(fam, "name", str(fam)),
            "pread_host_memory": sp.host_memory()}
    t0 = time.perf_counter()
    begin_load_on(engine, lambda: engine.begin_load(a.repo, local_files_only = False, hf_token = None, model_kind = kind))
    status, err = {}, None
    while time.perf_counter() - t0 < 3600:
        prog = engine.load_progress() or {}
        status = engine.status() or {}
        err = prog.get("error")
        if status.get("loaded") or err:
            break
        time.sleep(0.5)
    info["load_s"] = round(time.perf_counter() - t0, 1)
    info["reader"] = getattr(sp, "last_reader_decision", None)
    if not status.get("loaded"):
        say("FAILED", {"phase": "load", "error": str(err)[-3000:], **info})
        sys.exit(2)
    say("READY", info)
    if a.render:
        res = engine.generate(prompt = "A red fox standing in fresh snow at dawn, detailed fur, soft light",
                              width = 512, height = 512, steps = 4, guidance = 1.0, seed = 20261209)
        img = res["images"][0]
        if not hasattr(img, "save"):
            import base64
            from PIL import Image
            if isinstance(img, str):
                img = base64.b64decode(img.split(",", 1)[-1])
            img = Image.open(io.BytesIO(img))
        import numpy as np
        arr = np.asarray(img.convert("RGB"))
        if a.png:
            img.save(a.png)
        say("RESULT", {"pixel_sha256": hashlib.sha256(arr.tobytes()).hexdigest(), "shape": list(arr.shape),
                       "mean": float(arr.mean()), "std": float(arr.std())})
    try:
        engine.unload()
    except Exception:  # noqa: BLE001
        pass
    sys.exit(0)
except SystemExit:
    raise
except BaseException:  # noqa: BLE001
    say("FAILED", {"phase": "exception", "error": traceback.format_exc()[-3000:]})
    sys.exit(3)
