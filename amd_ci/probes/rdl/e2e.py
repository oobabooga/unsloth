#!/usr/bin/env python3
"""(rdna lanes: + scheduler step clock, ZERO_TAIL env) One fresh Studio process: load Qwen-Image-2.1 (AUTO: W8A8 on the RDNA Triton kernels on gfx1151 Linux) from
--checkout, run the --plan steps (a size = one timed render; "idle" = wait until the deferred tile race is done,
at least --idle-min s, at most --idle-max s), and record every render's wall time, image pixel hash, and every
RDNA tile-race decision: race._decide (inline, on the caller's thread) and race._run_unit (deferred unit, on the
deferred-race thread) with their thread names. Writes JSON to --out. Arm flags come from the caller's env.

  child.py --checkout TREE --out rec.json --label L [--store delete|keep] [--plan 1024,idle,1024,1344] [--steps 8]"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--label", required = True)
ap.add_argument("--store", default = "keep", choices = ("delete", "keep"))
ap.add_argument("--plan", default = "1024,idle,1024,1344")
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--idle-min", type = float, default = 5.0)
ap.add_argument("--idle-max", type = float, default = 180.0)
ap.add_argument("--repo", default = "unsloth/Qwen-Image-2.1")
ap.add_argument("--rest-after", action = "store_true")
a = ap.parse_args()
backend = Path(a.checkout).resolve() / "studio" / "backend"
sys.path.insert(0, str(backend))
os.chdir(str(backend))
ENVS = ("UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE", "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_DEFER",
        "UNSLOTH_NATIVE_INT8_RDNA_ZERO_TAIL")
rec: dict = {"label": a.label, "env": {k: os.environ.get(k) for k in ENVS}, "checkout": str(Path(a.checkout).resolve()),
             "triton_cache": os.environ.get("TRITON_CACHE_DIR"), "renders": [], "decides": [], "units": [],
             "idles": []}
out = Path(a.out)


def save():
    out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")


def image_hash(res) -> list:
    """sha256 of each image's decoded pixels (mode, size, bytes): container metadata never differs a compare."""
    from PIL import Image
    import base64
    import io
    got = []
    imgs = res.get("images") if isinstance(res, dict) else None
    for im in imgs or []:
        try:
            if isinstance(im, str):
                s = im.split(",", 1)[1] if im.startswith("data:") else im
                p = Path(s) if len(s) < 4096 else None
                raw = p.read_bytes() if p is not None and p.is_file() else base64.b64decode(s)
                im = Image.open(io.BytesIO(raw))
            elif isinstance(im, (bytes, bytearray)):
                im = Image.open(io.BytesIO(bytes(im)))
            im.load()
            h = hashlib.sha256(f"{im.mode}|{im.size}|".encode() + im.tobytes()).hexdigest()
            got.append(h[:20])
        except Exception as e:  # noqa: BLE001
            got.append(f"unhashable:{type(e).__name__}")
    return got


t_proc = time.perf_counter()
try:
    import torch

    import core.inference.diffusion_rdna_int8_tile_race as race
    import core.inference.diffusion_native_w8a8_rdna as rdna
    import core.inference.diffusion_int8_cutlass_defer as defer

    rec["torch"] = torch.__version__
    rec["race_file"] = race.__file__
    rec["has_defer"] = hasattr(race, "DEFER_ENV")
    rec["race_mode"] = race.race_mode()
    rec["defer_enabled"] = bool(getattr(race, "defer_enabled", lambda: False)())
    store_path = race._store()._path()
    rec["store_path"] = str(store_path)
    if a.store == "delete" and store_path is not None and store_path.is_file():
        store_path.unlink()
    rec["store_present_at_start"] = bool(store_path and store_path.is_file())
    if rec["store_present_at_start"]:
        rec["store_at_start"] = json.loads(store_path.read_text(encoding = "utf-8"))
    phase = ["load"]
    seen: dict = {}
    real_pick = race.pick

    def pick_spy(index, launch, today_cfg, xq, xs, wq, ws, bias, out_, m, n, k):
        if index is not None and m >= race._RACE_MIN_M:
            key = f"{n}x{k}|m{race.row_bucket(m)}|{out_.dtype}|bias{int(bias is not None)}"
            d = seen.setdefault(key, {"first_phase": phase[0], "m": set(), "calls": 0})
            d["m"].add(int(m))
            d["calls"] += 1
        return real_pick(index, launch, today_cfg, xq, xs, wq, ws, bias, out_, m, n, k)

    race.pick = pick_spy
    real_decide = race._decide

    def decide_timed(torch_, launch, today_cfg, key, *rest):
        torch_.cuda.current_stream().synchronize()
        t0 = time.perf_counter()
        try:
            return real_decide(torch_, launch, today_cfg, key, *rest)
        finally:
            torch_.cuda.current_stream().synchronize()
            rec["decides"].append({"key": race._skey(key, today_cfg), "phase": phase[0],
                                   "s": round(time.perf_counter() - t0, 4),
                                   "thread": threading.current_thread().name})

    race._decide = decide_timed
    if hasattr(race, "_run_unit"):
        real_unit = race._run_unit

        def unit_timed(torch_, launch, spec, key, stop):
            t0 = time.perf_counter()
            res = "raised"
            try:
                got = real_unit(torch_, launch, spec, key, stop)
                res = "win" if got[0] is not None else "today"
                return got
            except BaseException as e:  # noqa: BLE001
                res = type(e).__name__
                raise
            finally:
                torch_.cuda.current_stream().synchronize()
                rec["units"].append({"key": race._skey(key, spec["today"]), "kind": spec["kind"], "phase": phase[0],
                                     "s": round(time.perf_counter() - t0, 4), "result": res,
                                     "thread": threading.current_thread().name})

        race._run_unit = unit_timed

    from core.inference.diffusion import get_diffusion_backend

    b = get_diffusion_backend()
    t0 = time.perf_counter()
    b.load_pipeline(a.repo)
    rec["load_s"] = round(time.perf_counter() - t0, 2)
    rec["report_after_load"] = race.report()
    rec["zero_tail"] = bool(getattr(rdna, "_ZERO_TAIL", False))
    rec["has_zero_tail"] = hasattr(rdna, "_ZERO_TAIL")
    zt_calls = {"on": 0, "off": 0}
    if hasattr(rdna, "zero_tail"):
        real_zt = rdna.zero_tail

        def zt_count(cfg):
            got = real_zt(cfg)
            zt_calls["on" if got else "off"] += 1
            return got

        rdna.zero_tail = zt_count
    rec["zt_calls"] = zt_calls
    # step clock: a synchronized timestamp after every scheduler.step (same cost in every arm)
    stamps: list = []
    import core.inference.diffusion as dmod
    real_cfs = dmod.cross_forward_step

    def cfs_timed(pipe_, step_index, *args, **kw):
        torch.cuda.synchronize()
        stamps.append(time.perf_counter())
        return real_cfs(pipe_, step_index, *args, **kw)

    dmod.cross_forward_step = cfs_timed
    rec["scheduler"] = "callback_on_step_end clock (cross_forward_step)"
    rec["rdna_state"] = rdna.state()
    ri = 0
    for step in a.plan.split(","):
        if step == "idle":
            phase[0] = f"idle_after_render{ri}"
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < a.idle_max:
                rep = race.report()
                st = defer.status()
                if not rep.get("pending", 0) and not defer.pending() and not st.get("running"):
                    break
                time.sleep(0.25)
            done_s = time.perf_counter() - t0
            if a.rest_after:
                time.sleep(a.idle_min)  # the same rest after the race in every arm (GPU clocks / heat)
            elif done_s < a.idle_min:
                time.sleep(a.idle_min - done_s)
            rep = race.report()
            rec["idles"].append({"after_render": ri, "done_s": round(done_s, 2), "pending": rep.get("pending"),
                                 "published": rep.get("published"), "races": rep.get("races"),
                                 "defer_status": defer.status()})
            save()
            continue
        s = int(step)
        phase[0] = f"render{ri}_{s}"
        nd, nu = len(rec["decides"]), len(rec["units"])
        torch.cuda.synchronize()
        stamps.clear()
        t0 = time.perf_counter()
        res = b.generate(prompt = "a red fox reading a newspaper in a sunlit cafe, detailed photo", width = s,
                         height = s, steps = a.steps, guidance = 1.0, seed = 1234, live_preview = False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rep = race.report()
        dec = rec["decides"][nd:]
        st_ = [t0] + list(stamps)
        step_s = [round(st_[i + 1] - st_[i], 4) for i in range(len(st_) - 1)]
        rec["renders"].append({"size": s, "wall_s": round(dt, 3), "hash": image_hash(res), "step_s": step_s,
                               "s_per_step_from3": (round(sum(step_s[2:]) / len(step_s[2:]), 4)
                                                    if len(step_s) >= 4 else None),
                               "race_s": round(sum(d["s"] for d in dec), 3), "decides": len(dec),
                               "decides_request": sum(1 for d in dec if "defer" not in d["thread"]),
                               "units_during": len(rec["units"]) - nu,
                               "races_total": rep["races"], "today_calls": rep["today_calls"],
                               "tile_calls": rep["tile_calls"], "published": rep.get("published"),
                               "pending": rep.get("pending")})
        ri += 1
        save()
    rec["report"] = race.report()
    rec["defer_status"] = defer.status()
    rec["keys_seen"] = {k: {"first_phase": v["first_phase"], "m": sorted(v["m"]), "calls": v["calls"]}
                        for k, v in seen.items()}
    rec["store_at_end"] = (json.loads(store_path.read_text(encoding = "utf-8"))
                           if store_path is not None and store_path.is_file() else None)
    rec["ok"] = True
except BaseException as e:  # noqa: BLE001
    rec["ok"] = False
    rec["error"] = f"{type(e).__name__}: {e}"
    rec["traceback"] = traceback.format_exc()[-6000:]
rec["proc_s"] = round(time.perf_counter() - t_proc, 2)
save()
sys.stdout.flush()
os._exit(0)
