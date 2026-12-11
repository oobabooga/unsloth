#!/usr/bin/env python3
"""One Studio video render arm per process: Studio's own VideoBackend (begin_load + generate, as the app runs it) on
Wan2.2-TI2V-5B (public), the tree under --backend. Two renders (first = warm, self-check), the second timed; frames
saved for parity; video_wan_fused counters, the ROCm guard outcomes (each guard function wrapped and tallied, when the
tree has it) and Studio's load status recorded. No token is read or passed.

  python render.py --backend <tree>/studio/backend --work DIR --out o.json --tag base_r0 [--speed eager]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
GUARDS = ("_traced", "_rocm_call_ok", "_hooked_attention", "_rocm_affine_ok", "_eligible", "_rocm_wanted")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required = True)
    ap.add_argument("--work", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--tag", default = "")
    ap.add_argument("--speed", default = "eager")
    ap.add_argument("--width", type = int, default = 832)
    ap.add_argument("--height", type = int, default = 480)
    ap.add_argument("--frames", type = int, default = 41)
    ap.add_argument("--steps", type = int, default = 8)
    a = ap.parse_args()
    sys.path.insert(0, a.backend)
    out, work = Path(a.out), Path(a.work)
    work.mkdir(parents = True, exist_ok = True)
    res: dict = {"tag": a.tag, "speed": a.speed}

    def save():
        out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")
    try:
        import numpy as np
        import torch
        from core.inference import video as V
        from core.inference import video_wan_fused as wf
        res["studio_file"] = wf.__file__
        res["env"] = {"torch": torch.__version__, "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
        tally: dict = {}

        def wrap(name):
            fn = getattr(wf, name)

            def w(*args, **kw):
                r = fn(*args, **kw)
                tally.setdefault(name, {}).setdefault(str(bool(r)), 0)
                tally[name][str(bool(r))] += 1
                if name == "_eligible" and not r and "first_false" not in tally:
                    x = args[1] if len(args) > 1 else None
                    tally["first_false"] = {"grad": torch.is_grad_enabled(), "inference": torch.is_inference_mode_enabled(),
                                            "dtype": str(getattr(x, "dtype", None)), "shape": str(getattr(x, "shape", None)),
                                            "device": str(getattr(x, "device", None))}
                return r
            setattr(wf, name, w)
        for g in GUARDS:
            if hasattr(wf, g):
                wrap(g)
        captured: dict = {}
        orig = V.VideoBackend._encode_mp4

        def grab(video_frames, fps, audio, pipe, **k):
            captured["frames"] = video_frames
            return orig(video_frames, fps, audio, pipe, **k)
        V.VideoBackend._encode_mp4 = staticmethod(grab)
        eng = V.VideoBackend()
        t = time.time()
        eng.begin_load(REPO, local_files_only = False, speed_mode = a.speed)
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() - t > 3600:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        res["load_s"] = round(time.time() - t, 1)
        st = eng.status() or {}
        res["status"] = {k: st.get(k) for k in ("family", "dtype", "speed_mode", "speed_optims", "offload_policy",
                                                 "memory_mode", "attention_backend", "transformer_cache", "bg_compile")}
        res["installed"] = wf.is_installed()
        save()
        res["renders"] = []
        for i in range(2):
            c0 = dict(wf.counts())
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = eng.generate(prompt = "A red fox runs through fresh snow in a pine forest at sunrise, cinematic",
                             negative_prompt = None, width = a.width, height = a.height, num_frames = a.frames,
                             fps = 24, steps = a.steps, guidance = 5.0, seed = 1234)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            c1 = dict(wf.counts())
            res["renders"].append({"wall_s": round(dt, 3), "counts": {k: c1.get(k, 0) - c0.get(k, 0) for k in c1},
                                   "num_frames": r.get("num_frames"), "width": r.get("width"), "height": r.get("height")})
            fr = captured.get("frames")
            arr = np.stack([np.asarray(f) for f in fr]) if isinstance(fr, (list, tuple)) else np.asarray(fr)
            res["renders"][-1]["frames_shape"] = list(arr.shape)
            res["renders"][-1]["frames_dtype"] = str(arr.dtype)
            np.save(work / f"render_{a.tag}_{i}.npy", arr)
            save()
        res["guard_tally"] = tally
        res["verified"] = {str(k): v for k, v in getattr(wf, "_VERIFIED", {}).items()}
        try:
            phases = getattr(eng, "_last_phase_timings", None)
            res["phases"] = phases
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-4000:]
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
