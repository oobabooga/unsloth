#!/usr/bin/env python3
"""Probe: a7 round 9 items on gfx1151, one checkout (state). Observes only (criteria/a7r9.py).

Each arm is a fresh child process that loads Studio's DiffusionBackend from this checkout, renders once with
engagement counters on (q21: diffusion_qwenimage21_eager.STATS; krea2: rdna.rotq / rdna.w8a8_mm call counts and the
RDNA rotated Linear census), then --timed renders with a synchronized transformer pre-hook (per-step ms) and peak
memory. Same prompt + seed everywhere, so every image of a task must hash the same across arms and states.
Plan items: <task>-<W>-<H>-<arm>[-<timed>],...  task q21 (Qwen/Qwen-Image-2.1-Turbo, Studio default load) or krea2
(krea/Krea-2-Turbo, transformer_quant int8); arm on or kill (head only: the patch's kill switch), optional -N timed renders. JSON to --out only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
PROMPT = "A red fox sitting in a snowy forest at dawn, soft golden light, detailed fur, photograph"
SEED = 1234
MODELS = {"zfp8": "Tongyi-MAI/Z-Image-Turbo", "zi8": "Tongyi-MAI/Z-Image-Turbo"}
QUANT = {"zfp8": "fp8", "zi8": "int8"}
KILL_ENV = {"zfp8": "UNSLOTH_DIFFUSION_FP8_DEQUANT_ROCM_PITCH", "zi8": "UNSLOTH_DIFFUSION_FP8_DEQUANT_ROCM_PITCH"}


def _w(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def _scalar_status(st: dict) -> dict:
    return {k: v for k, v in (st or {}).items() if isinstance(v, (str, int, float, bool, type(None)))}


def child(checkout: Path, task: str, width: int, height: int, timed: int, png: str, out: Path) -> dict:
    be = str(checkout / "studio" / "backend")
    sys.path.insert(0, be)
    res: dict = {"task": task, "width": width, "height": height, "renders": [], "errors": []}

    def dump():
        _w(out, res)

    import torch

    from core.inference.diffusion import DiffusionBackend
    from core.inference.diffusion_families import default_generation_params

    model = MODELS[task]
    steps, guidance = default_generation_params(model)
    res["steps"], res["guidance"] = steps, guidance
    kw = {"transformer_quant": QUANT[task], "text_encoder_quant": "none"}
    res["load_kwargs"] = kw
    eng = DiffusionBackend()
    t0 = time.time()
    eng.begin_load(model, local_files_only = False, **kw)
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            raise RuntimeError(f"load failed: {p.get('error')}")
        if time.time() - t0 > 5400:
            raise TimeoutError(str(p))
        time.sleep(0.5)
    res["load_s"] = round(time.time() - t0, 1)
    res["status"] = _scalar_status(eng.status())
    pipe = eng._state.pipe
    tr = pipe.transformer
    procs: dict = {}
    for m in tr.modules():
        pr = getattr(m, "processor", None)
        if pr is not None and not isinstance(pr, dict):
            n = type(pr).__name__
            procs[n] = procs.get(n, 0) + 1
    res["processors"] = procs
    res["n_blocks"] = len(getattr(tr, "transformer_blocks", []) or [])
    dump()

    counts = {"rotq": 0, "mm": 0}
    restore = []
    if task == "krea2":
        from core.inference import diffusion_int8_gemm as gemm
        from core.inference import diffusion_native_w8a8_rdna as rdna

        res["rdna_rotated_linears"] = sum(1 for m in tr.modules() if gemm.rdna_native_rotated(m))
        res["rdna_rotated_linears_on"] = sum(
            1 for m in tr.modules() if gemm.rdna_native_rotated(m) and getattr(m, "_rdna", False)
        )
        orig_rotq, orig_mm = rdna.rotq, rdna.w8a8_mm

        def rotq(*a, **k):
            counts["rotq"] += 1
            return orig_rotq(*a, **k)

        def mm(*a, **k):
            counts["mm"] += 1
            return orig_mm(*a, **k)

        rdna.rotq, rdna.w8a8_mm = rotq, mm
        restore.append(lambda: (setattr(rdna, "rotq", orig_rotq), setattr(rdna, "w8a8_mm", orig_mm)))
        blk = tr.transformer_blocks[0]
        res["blk0_proc_shared_flag"] = getattr(blk.attn.processor, "_unsloth_shared_rotq", None)
        res["blk0_ff_shared_flag"] = blk.ff.__dict__.get("_unsloth_krea2_shared_rotq")

    from core.inference import diffusion_fp8_dequant as fdq

    deq = {"calls": 0, "pitched": 0, "strides": {}}
    orig_dr = fdq.dequant_rows

    def dr(*a, **k):
        out = orig_dr(*a, **k)
        deq["calls"] += 1
        try:
            if out.dim() == 2 and out.stride(0) != out.shape[1]:
                deq["pitched"] += 1
        except Exception:  # noqa: BLE001
            pass
        return out

    fdq.dequant_rows = dr
    for modname in ("core.inference.diffusion_native_quant", "core.inference.diffusion_comfy_quant"):
        mod = sys.modules.get(modname)
        if mod is not None and getattr(mod, "dequant_rows", None) is orig_dr:
            setattr(mod, "dequant_rows", dr)
            deq.setdefault("patched", []).append(modname)
    res["has_pitch"] = hasattr(fdq, "_rocm_out_pitch")
    from collections import Counter
    res["linear_types"] = dict(Counter(type(m).__name__ for m in tr.modules() if "Linear" in type(m).__name__))

    marks: list = []

    def pre(_m, _a, _k=None):
        torch.cuda.synchronize()
        marks.append(time.perf_counter())

    q21e = sys.modules.get("core.inference.diffusion_qwenimage21_eager")
    for i in range(1 + timed):
        engaged = i == 0
        if i == 1:
            for r in restore:
                r()
            restore.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        h = tr.register_forward_pre_hook(pre) if not engaged else None
        if q21e is None:
            q21e = sys.modules.get("core.inference.diffusion_qwenimage21_eager")
        stats0 = dict(getattr(q21e, "STATS", {}) or {}) if q21e is not None else None
        c0 = dict(counts)
        deq["calls"] = deq["pitched"] = 0
        marks.clear()
        torch.cuda.synchronize()
        t = time.perf_counter()
        g = eng.generate(prompt = PROMPT, negative_prompt = None, width = width, height = height, steps = steps,
                         guidance = guidance, seed = SEED)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
        if h is not None:
            h.remove()
        img = g["images"][0]
        rec = {"i": i, "wall_s": round(wall, 3), "sha": hashlib.sha256(img.tobytes()).hexdigest()[:20],
               "size": list(img.size)}
        if q21e is None:
            q21e = sys.modules.get("core.inference.diffusion_qwenimage21_eager")
        if q21e is not None:
            s1 = dict(getattr(q21e, "STATS", {}) or {})
            rec["q21_stats_delta"] = {k: s1.get(k, 0) - (stats0 or {}).get(k, 0) for k in s1}
        if task == "krea2":
            rec["rdna_calls"] = {k: counts[k] - c0[k] for k in counts}
        rec["dequant"] = {"calls": deq["calls"], "pitched": deq["pitched"]}
        deq["calls"] = deq["pitched"] = 0
        if marks:
            d = [(b - a) * 1000 for a, b in zip(marks, marks[1:])]
            rec["tr_calls"] = len(marks)
            rec["step_ms"] = [round(x, 2) for x in d]
            if d:
                rec["step_ms_median"] = sorted(d)[len(d) // 2]
        if engaged and png:
            img.save(png)
            rec["png"] = png
        res["renders"].append(rec)
        dump()
    res["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
    res["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    try:
        eng.unload()
    except Exception:  # noqa: BLE001
        pass
    return res


def _run_child(checkout: Path, item: dict, timed: int, tmp: Path, tag: str, png: str, timeout: float) -> dict:
    out = tmp / f"child_{tag}.json"
    cmd = [sys.executable, str(HERE), "--child", item["task"], str(item["w"]), str(item["h"]), str(timed),
           png or "", "--checkout", str(checkout), "--out", str(out)]
    env = dict(os.environ)
    if item["arm"] == "kill":
        env[KILL_ENV[item["task"]]] = "0"
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output = True, text = True, timeout = timeout, encoding = "utf-8",
                           errors = "replace", env = env)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-4000:]
    except subprocess.TimeoutExpired as exc:
        rc, tail = "TIMEOUT", str(exc)[-500:]
    rec = {"rc": rc, "wall_s": round(time.perf_counter() - t0, 1), "arm": item["arm"], "task": item["task"],
           "w": item["w"], "h": item["h"]}
    if out.exists():
        try:
            rec["data"] = json.loads(out.read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            rec["read_error"] = repr(exc)
    if rc != 0 or not rec.get("data", {}).get("renders"):
        rec["tail"] = tail
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = None)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--plan", default = "q21-1536-1536-on")
    ap.add_argument("--head-plan", default = None, help = "plan for the head state (default --plan)")
    ap.add_argument("--timed", type = int, default = 2)
    ap.add_argument("--child-timeout", type = float, default = 5400)
    ap.add_argument("--child", nargs = "*", default = None)
    a = ap.parse_args()
    if a.child is not None:
        task, w, h, timed, png = (a.child + [""])[:5]
        try:
            data = child(a.checkout, task, int(w), int(h), int(timed), png, a.out)
        except Exception:  # noqa: BLE001
            data = json.loads(a.out.read_text(encoding = "utf-8")) if a.out.exists() else {}
            data.setdefault("errors", []).append(traceback.format_exc()[-4000:])
        _w(a.out, data)
        return 0

    tmp = a.out.parent / f"a8r10e2e_{a.state or 'x'}"
    tmp.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "platform": sys.platform, "runs": [],
                 "env": {k: os.environ.get(k) for k in ("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "HF_HOME",
                                                         "UNSLOTH_STUDIO_HOME", "HIP_VISIBLE_DEVICES")}}
    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    except Exception as exc:  # noqa: BLE001
        obs["torch_error"] = repr(exc)
    plan = a.head_plan if (a.state == "head" and a.head_plan) else a.plan
    items = []
    for tok in [t for t in plan.split(",") if t]:
        task, w, h, arm, *rest = tok.split("-")
        items.append({"task": task, "w": int(w), "h": int(h), "arm": arm,
                      "timed": int(rest[0]) if rest else a.timed})
    seen: set = set()
    for i, it in enumerate(items):
        key = (it["task"], it["w"], it["arm"])
        png = "" if key in seen else str(tmp / f"{a.state}_{it['task']}_{it['w']}_{it['arm']}.png")
        seen.add(key)
        rec = _run_child(a.checkout, it, it["timed"], tmp, f"{i}_{it['task']}_{it['arm']}", png, a.child_timeout)
        rec["order"] = i
        obs["runs"].append(rec)
        _w(a.out, obs)
    _w(a.out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
