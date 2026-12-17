#!/usr/bin/env python3
"""One cold-load arm: Studio's per-component assembler (DiffusionBackend._assemble_pipe, the FLUX.3 / Krea-2 call site
the PR scopes) loads a local snapshot from a Studio backend tree, places it on the GPU, renders one seeded image.

Records: whole load seconds (assembly + .to(device) + sync), per-component from_pretrained seconds, which safetensors
reader every shard open used (spies under the pread scope: transformers.modeling_utils.safe_open, safetensors.safe_open,
safetensors.torch.safe_open), the ROCm gate decision, peak process RSS / commit, min host MemAvailable, Linux page cache
before and after evicting the snapshot (POSIX_FADV_DONTNEED per file; the Windows driver hands a fresh unbuffered copy
instead), and the sha256 of the rendered pixels.

  python cpread_arm.py --backend TREE/studio/backend --model flux3|krea2 --snap DIR --arm NAME --out rec.json
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required = True)
ap.add_argument("--model", required = True, choices = ("flux3", "krea2"))
ap.add_argument("--snap", required = True)
ap.add_argument("--arm", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 4)
ap.add_argument("--size", type = int, default = 512)
ap.add_argument("--device", default = "cuda:0")
ap.add_argument("--no-evict", action = "store_true")
ap.add_argument("--no-render", action = "store_true")
ap.add_argument("--place-cpu", action = "store_true", help = "keep the pipeline on CPU (card too small); render with model CPU offload")
a = ap.parse_args()

FAMILY = {"flux3": "flux.3-klein", "krea2": "krea-2"}[a.model]
PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed photograph"
out = Path(a.out)
out.parent.mkdir(parents = True, exist_ok = True)
rec: dict = {"arm": a.arm, "model": a.model, "family": FAMILY, "backend": a.backend, "platform": sys.platform,
             "env": {k: os.environ.get(k) for k in ("UNSLOTH_CUSTOM_PIPELINE_PREAD", "UNSLOTH_SAFETENSORS_PREAD",
                                                    "UNSLOTH_SAFETENSORS_FADVISE")},
             "verdict": "error"}


def save() -> None:
    out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")


def meminfo() -> dict:
    res = {}
    try:
        with open("/proc/meminfo", encoding = "ascii") as fh:
            for line in fh:
                k, _, v = line.partition(":")
                if k in ("MemAvailable", "MemTotal", "Cached", "MemFree"):
                    res[k + "_gib"] = round(int(v.split()[0]) / 1048576, 2)
    except OSError:
        try:
            import psutil
            vm = psutil.virtual_memory()
            res = {"MemAvailable_gib": round(vm.available / 2**30, 2), "MemTotal_gib": round(vm.total / 2**30, 2)}
        except Exception:  # noqa: BLE001
            pass
    return res


def snapshot_files() -> list:
    return [p for p in Path(a.snap).rglob("*") if p.is_file()]


def evict() -> dict:
    """POSIX_FADV_DONTNEED on every snapshot file (no root needed; clean unmapped pages leave the cache)."""
    if not hasattr(os, "posix_fadvise"):
        return {"method": "none (no posix_fadvise; the driver gives each arm a fresh unbuffered copy)"}
    before = meminfo().get("Cached_gib")
    n = 0
    for p in snapshot_files():
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            n += 1
        finally:
            os.close(fd)
    time.sleep(0.5)
    return {"method": "posix_fadvise DONTNEED per file", "files": n, "cached_before_gib": before,
            "cached_after_gib": meminfo().get("Cached_gib")}


rec["snap_gib"] = round(sum(p.stat().st_size for p in snapshot_files() if p.suffix == ".safetensors") / 2**30, 2)
rec["evict"] = {"method": "skipped"} if a.no_evict else evict()
rec["mem_start"] = meminfo()
save()

# peak sampler: process RSS, host MemAvailable
peak = {"rss_gib": 0.0, "min_avail_gib": None}
stop = threading.Event()


def sampler() -> None:
    try:
        import psutil
        proc = psutil.Process()
    except Exception:  # noqa: BLE001
        proc = None
    while not stop.is_set():
        try:
            if proc is not None:
                peak["rss_gib"] = max(peak["rss_gib"], proc.memory_info().rss / 2**30)
            av = meminfo().get("MemAvailable_gib")
            if av is not None:
                peak["min_avail_gib"] = av if peak["min_avail_gib"] is None else min(peak["min_avail_gib"], av)
        except Exception:  # noqa: BLE001
            pass
        stop.wait(0.1)


threading.Thread(target = sampler, daemon = True).start()

try:
    t_import = time.perf_counter()
    sys.path.insert(0, os.path.abspath(a.backend))
    import torch
    import safetensors
    import safetensors.torch
    import transformers
    import transformers.modeling_utils as modeling_utils
    import diffusers

    rec["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                       "transformers": transformers.__version__, "diffusers": diffusers.__version__,
                       "safetensors": safetensors.__version__, "python": sys.version.split()[0]}
    rec["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    reads: list = []

    def spy(site: str, fn):
        @functools.wraps(fn)
        def wrapped(filename, *args, **kwargs):
            reads.append({"site": site, "file": f"{Path(str(filename)).parent.name}/{Path(str(filename)).name}",
                          "backend": kwargs.get("backend") or "default(mmap)"})
            return fn(filename, *args, **kwargs)
        return wrapped

    modeling_utils.safe_open = spy("transformers", modeling_utils.safe_open)
    safetensors.safe_open = spy("diffusers", safetensors.safe_open)
    safetensors.torch.safe_open = spy("diffusers", safetensors.torch.safe_open)

    comps: list = []

    def timed_from_pretrained(base):
        orig = base.from_pretrained.__func__

        def fp(cls, *args, **kwargs):
            t = time.perf_counter()
            r = orig(cls, *args, **kwargs)
            comps.append({"class": cls.__name__, "seconds": round(time.perf_counter() - t, 3)})
            return r
        base.from_pretrained = classmethod(fp)

    timed_from_pretrained(transformers.PreTrainedModel)
    timed_from_pretrained(diffusers.ModelMixin)

    from core.inference import diffusion
    from core.inference import safetensors_pread as sp
    from core.inference import host_pinning
    from core.inference.diffusion_families import detect_family

    if os.environ.get("CPREAD_FAKE_INTEGRATED") == "1":  # CPU dry run of the harness only
        host_pinning.device_integrated_status = lambda device = None: True
        rec["fake_integrated"] = True
    rec["has_custom_scope"] = hasattr(diffusion, "_custom_pipeline_load")
    rec["integrated"] = {"cuda": host_pinning.cuda_is_integrated(a.device),
                         "rocm": host_pinning.rocm_is_integrated(a.device)}
    rec["import_s"] = round(time.perf_counter() - t_import, 2)
    fam = detect_family("", override = FAMILY)
    dtype = torch.bfloat16
    save()

    sync = torch.cuda.synchronize if a.device.startswith("cuda") else (lambda: None)
    sync()
    t0 = time.perf_counter()
    if a.place_cpu:  # the scope still sees the real target device; only the final .to(device) is skipped
        diffusers.DiffusionPipeline.to = lambda self, *args, **kwargs: self
    pipe = diffusion.DiffusionBackend._assemble_pipe(
        None, a.snap, None, dtype, None, a.device, base_local_dir = a.snap, fam = fam, fetch_base = a.snap,
        local_files_only = True,
    )
    sync()
    rec["load_s"] = round(time.perf_counter() - t0, 2)
    rec["components"] = comps
    rec["reader_decision"] = sp.last_reader_decision
    rec["fadvise_calls"] = sp.fadvise_calls
    summary: dict = {}
    for r in reads:
        key = f"{r['site']}:{r['backend']}"
        summary[key] = summary.get(key, 0) + 1
    rec["reads"] = summary
    rec["read_files"] = reads[:400]
    rec["pread_engaged"] = any(r["backend"] == "pread" for r in reads)
    rec["mem_after_load"] = meminfo()
    rec["peak_rss_after_load_gib"] = round(peak["rss_gib"], 2)
    rec["cuda_alloc_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    save()

    if not a.no_render:
        t1 = time.perf_counter()
        if a.place_cpu:
            pipe.enable_model_cpu_offload(gpu_id = 0)
        gen = torch.Generator(device = a.device.split(":")[0]).manual_seed(1234)
        with torch.inference_mode():
            res = pipe(prompt = PROMPT, height = a.size, width = a.size, num_inference_steps = a.steps,
                       generator = gen)
        sync()
        rec["render_s"] = round(time.perf_counter() - t1, 2)
        img = res.images[0]
        import numpy as np
        arr = np.asarray(img)
        rec["image_sha256"] = hashlib.sha256(arr.tobytes()).hexdigest()
        rec["image_shape"] = list(arr.shape)
        try:
            img.save(out.with_suffix(".png"))
        except Exception:  # noqa: BLE001
            pass
    rec["verdict"] = "ok"
except Exception as exc:  # noqa: BLE001
    rec["error"] = repr(exc)[:1500]
    rec["traceback"] = traceback.format_exc()[-6000:]
finally:
    stop.set()
    time.sleep(0.15)
    rec["peak_rss_gib"] = round(peak["rss_gib"], 2)
    rec["min_avail_gib"] = peak["min_avail_gib"]
    if sys.platform == "win32":
        try:
            import psutil
            mi = psutil.Process().memory_info()
            rec["win_peak_wset_gib"] = round(mi.peak_wset / 2**30, 2)
            rec["win_peak_commit_gib"] = round(mi.peak_pagefile / 2**30, 2)
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            import resource
            rec["ru_maxrss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        except Exception:  # noqa: BLE001
            pass
    save()
    print(f"ARM {a.arm} {a.model} verdict={rec['verdict']} load_s={rec.get('load_s')} "
          f"engaged={rec.get('pread_engaged')} reads={rec.get('reads')} sha={str(rec.get('image_sha256'))[:16]}",
          flush = True)
sys.exit(0 if rec["verdict"] == "ok" else 1)
