#!/usr/bin/env python3
"""Probe: the free-memory figures diffusion_memory's five generate-time checks read, on this state's checkout, with
torch holding a known allocator cache (observes only; judged by criteria/mgi_win.py or mgi_lnx.py).

Holds ALLOC_GIB allocated and CACHE_GIB more reserved-but-free, then records raw torch.cuda.mem_get_info,
utils.hardware.trusted_mem_get_info, memory_reserved / allocated, and what each check computed:
  encode_available_mib, live_reference_shortfall_mib (need = total), release_for_decode's shortfall,
  _stream_unet_instead_of_model_offload's free_mib, pin_denoiser_for_call's room (fake groups sized at total).
  python mgi_probe.py --state head --checkout <tree> --out obs.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import traceback
import types
from pathlib import Path

ALLOC_GIB, CACHE_GIB = 4, 8

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True)
a = ap.parse_args()
out = Path(a.out)
obs: dict = {"state": a.state, "sites": {}, "errors": []}


def save():
    out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


backend = Path(a.checkout).resolve() / "studio" / "backend"
sys.path.insert(0, str(backend))
try:
    import torch

    from utils import hardware as H
    from utils.hardware import hardware as HW
    from core.inference import diffusion_memory as dm

    obs["module_file"] = dm.__file__
    obs["platform"] = sys.platform
    obs["torch"] = torch.__version__
    obs["hip"] = getattr(torch.version, "hip", None)
    obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    try:
        H.detect_hardware()
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"detect_hardware: {e!r}"[:300])
    obs["free_untrusted"] = bool(HW.rocm_windows_free_is_untrusted())
    obs["has_trusted_helper"] = hasattr(dm, "_trusted_mem_get_info")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    raw0 = [int(x) for x in torch.cuda.mem_get_info(dev)]
    keep = torch.empty(ALLOC_GIB << 30, dtype = torch.uint8, device = dev)
    tmp = torch.empty(CACHE_GIB << 30, dtype = torch.uint8, device = dev)
    del tmp  # stays in torch's cache: reserved, not allocated
    torch.cuda.synchronize()
    raw = [int(x) for x in torch.cuda.mem_get_info(dev)]
    trusted = [int(x) for x in H.trusted_mem_get_info(dev)]
    reserved, allocated = int(torch.cuda.memory_reserved(dev)), int(torch.cuda.memory_allocated(dev))
    total = raw[1]
    obs.update({"raw_idle": raw0, "raw": raw, "trusted": trusted, "reserved": reserved, "allocated": allocated,
                "total_mib": total >> 20, "budget_reserve": int(dm.user_budget_reserve_bytes(dev, total)),
                "graph_held": int(dm._graph_held_cache_bytes(0)),
                # what free + cache should be: the card less what torch has allocated (other processes ignored)
                "honest_room_mib": (total - allocated - int(dm.user_budget_reserve_bytes(dev, total))) >> 20})
    save()
    S = obs["sites"]
    S["encode_available_mib"] = dm.encode_available_mib(dev)
    need = total >> 20
    S["live_reference_shortfall_mib"] = dm.live_reference_shortfall_mib(None, need, dev)
    S["decode_slack_mib"] = dm._DECODE_SLACK_MIB
    S["need_mib"] = need

    seen: dict = {}
    real = {k: getattr(dm, k) for k in ("decode_need_mib", "release_resident_groups", "unet_stream_room_mib",
                                           "unet_stream_lends_decode", "_offload_groups", "_resident_tensors",
                                           "_storage_nbytes")}
    try:
        dm.decode_need_mib = lambda *x, **k: need
        dm.release_resident_groups = lambda pipe, short, *x, **k: seen.setdefault("release_short", short) and None
        pipe = types.SimpleNamespace(**{dm.DECODE_LEND_ATTR: {"probe": 1}})
        dm.release_for_decode(pipe, width = 1024, height = 1024, device = dev)
        S["release_for_decode_short_mib"] = seen.get("release_short", 0)

        def room(free_mib, *x, **k):
            seen["unet_free_mib"] = free_mib
            return None

        dm.unet_stream_room_mib = room
        dm.unet_stream_lends_decode = lambda: False
        upipe = types.SimpleNamespace(unet = torch.nn.Linear(2, 2), transformer = None, vae = None)
        dm._stream_unet_instead_of_model_offload(upipe, "cuda:0")
        S["unet_stream_free_mib"] = seen.get("unet_free_mib")

        group = types.SimpleNamespace(offload_to_disk_path = None)
        dm._offload_groups = lambda m: [group]
        dm._resident_tensors = lambda g: [keep]
        # streamed weights the size of the whole card: they fit only a reading that exceeds the card
        dm._storage_nbytes = lambda t, *x: [total]
        records = []

        class _H(logging.Handler):
            def emit(self, r):
                records.append(r.getMessage())

        log = logging.getLogger("mgi_probe")
        log.setLevel(logging.INFO)
        log.addHandler(_H())
        try:
            r = dm.pin_denoiser_for_call(types.SimpleNamespace(transformer = object()), dev, activation_mib = 0,
                                         logger = log)
            S["pin_denoiser_returned"] = repr(r)[:80]
        except Exception as e:  # noqa: BLE001
            S["pin_denoiser_returned"] = f"raised {e!r}"[:200]
        S["pin_denoiser_logs"] = records[:4]
    finally:
        for k, v in real.items():
            setattr(dm, k, v)
    del keep
    obs["done"] = True
except Exception:  # noqa: BLE001
    obs["errors"].append(traceback.format_exc()[-3000:])
save()
