#!/usr/bin/env python3
"""One fresh Studio process: load Qwen-Image-2.1 (AUTO: W8A8 on the RDNA Triton kernels on gfx1151 Linux), render
1024^2 twice, optionally 1328^2 once; time each render and every RDNA int8 tile-race decision (race._decide, the work
pick() does inline on the request thread). Writes JSON to --out.

  child.py --checkout TREE --out rec.json --label on_a1 [--store delete|keep] [--sizes 1024,1024,1328] [--steps 8]
The race arm is set by the caller's environment (UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--label", required = True)
ap.add_argument("--store", default = "keep", choices = ("delete", "keep"))
ap.add_argument("--sizes", default = "1024,1024,1328")
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--repo", default = "unsloth/Qwen-Image-2.1")
a = ap.parse_args()
backend = Path(a.checkout).resolve() / "studio" / "backend"
sys.path.insert(0, str(backend))
os.chdir(str(backend))
rec: dict = {"label": a.label, "race_env": os.environ.get("UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"),
             "triton_cache": os.environ.get("TRITON_CACHE_DIR"), "renders": [], "decides": []}
out = Path(a.out)


def save():
    out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")


t_proc = time.perf_counter()
try:
    import torch

    import core.inference.diffusion_rdna_int8_tile_race as race
    import core.inference.diffusion_native_w8a8_rdna as rdna

    rec["torch"] = torch.__version__
    rec["hip"] = getattr(torch.version, "hip", None)
    rec["race_mode"] = race.race_mode()
    store_path = race._store()._path()
    rec["store_path"] = str(store_path)
    rec["store_existed"] = bool(store_path and store_path.is_file())
    if a.store == "delete" and store_path is not None and store_path.is_file():
        store_path.unlink()
    rec["store_present_at_start"] = bool(store_path and store_path.is_file())
    if rec["store_present_at_start"]:
        rec["store_at_start"] = json.loads(store_path.read_text(encoding = "utf-8"))

    # every (N, K, row bucket) a large call reaches, whatever the race mode
    seen: dict = {}
    phase = ["load"]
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
                                   "thread": __import__("threading").current_thread().name})

    race._decide = decide_timed

    from core.inference.diffusion import get_diffusion_backend

    b = get_diffusion_backend()
    t0 = time.perf_counter()
    info = b.load_pipeline(a.repo)
    rec["load_s"] = round(time.perf_counter() - t0, 2)
    rec["load_info"] = {k: info.get(k) for k in list(info)[:60]} if isinstance(info, dict) else str(info)[:2000]
    rec["report_after_load"] = race.report()
    rec["rdna_state"] = rdna.state()
    for i, s in enumerate(int(x) for x in a.sizes.split(",")):
        phase[0] = f"render{i}_{s}"
        nd = len(rec["decides"])
        try:
            tail = bool(b.load_tail_pending())
        except Exception:  # noqa: BLE001
            tail = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = b.generate(prompt = "a red fox reading a newspaper in a sunlit cafe, detailed photo", width = s,
                         height = s, steps = a.steps, guidance = 1.0, seed = 1234, live_preview = False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rep = race.report()
        rec["renders"].append({"size": s, "wall_s": round(dt, 3), "load_tail_pending": tail,
                               "race_s": round(sum(d["s"] for d in rec["decides"][nd:]), 3),
                               "decides": len(rec["decides"]) - nd, "races_total": rep["races"],
                               "today_calls": rep["today_calls"], "tile_calls": rep["tile_calls"],
                               "ok": isinstance(res, dict) and bool(res.get("images") or res.get("image")
                                                                    or res.get("paths") or res)})
        save()
    rec["report"] = race.report()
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
