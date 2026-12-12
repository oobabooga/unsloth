#!/usr/bin/env python3
"""Probe (codex r9 round 8, r8-01 + r8-02): RDNA W8A8 full-N tiles (UNSLOTH_RDNA_MM_FULL_N) and RDNA INT8 attention
inline tail (UNSLOTH_RDNA_ATTN_INLINE_TAIL). Observe only, writes JSON to --out.

Head state only (the base state records its environment). Head tree = base + both researcher patches (each behind its
own default-off switch). Fresh-process Studio renders of Qwen-Image-2.1-Turbo, transformer_quant=int8, speed unset
(the default render of an INT8 request, compiled tier), 1024^2 x 8 steps.
  variants: B = base tree; M = head tree + UNSLOTH_RDNA_MM_FULL_N=1; A = head tree + UNSLOTH_RDNA_ATTN_INLINE_TAIL=1.
  warm arms B M A (2 renders each: fills the tile / attention race stores and compile caches for each key set),
  then timed arms B M A A M B B A M (3 renders each).
Engagement is counted outside the compiled graph: JITFunction.run (the w8a8_mm launch always goes through it, and
records its FULL_N constexpr) and the INT8 attention _launch helper (plan meta INLINE_TAIL / EVEN_K / Sk). Both run
inside torch.library custom ops at runtime; the wrappers return straight to the original while dynamo traces.

  python r9r8_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
VARIANT_ENV = {"B": {}, "M": {"UNSLOTH_RDNA_MM_FULL_N": "1"}, "A": {"UNSLOTH_RDNA_ATTN_INLINE_TAIL": "1"}}

ARM_CHILD = r'''
import hashlib, json, os, statistics as st, sys, time, traceback
backend, gens, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.chdir(backend); sys.path.insert(0, backend)
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
obs = {"env_full_n": os.environ.get("UNSLOTH_RDNA_MM_FULL_N"), "env_inline": os.environ.get("UNSLOTH_RDNA_ATTN_INLINE_TAIL")}
def save():
    open(out_path, "w", encoding = "utf-8").write(json.dumps(obs, default = str))
FULL_N_TILES = {(64, 128, 128, 8, 4, 2), (128, 128, 128, 8, 8, 2), (128, 128, 128, 8, 4, 1),
                (64, 128, 128, 8, 4, 1), (64, 128, 128, 4, 8, 2), (64, 128, 128, 2, 8, 2)}
C = {"mm": 0, "mm_full_n": 0, "mm_would_full_n": 0, "attn": 0, "attn_inline": 0, "attn_ragged": 0,
     "attn_would_inline": 0}
SHAPES = {"mm": {}, "attn": {}}
def _compiling():
    try:
        import torch
        return bool(torch.compiler.is_compiling())
    except Exception:
        return False
try:
    import torch
    from triton.runtime.jit import JITFunction
    _run = JITFunction.run
    def run(self, *args, **kw):
        try:
            if not kw.get("warmup") and getattr(self, "__name__", None) == "w8a8_mm" and not _compiling():
                C["mm"] += 1
                full = bool(kw.get("FULL_N", False))
                C["mm_full_n"] += full
                m, n, k = args[6], args[7], args[8]
                cfg = (kw.get("BLOCK_M"), kw.get("BLOCK_N"), kw.get("BLOCK_K"), kw.get("GROUP_M"),
                       kw.get("num_warps"), kw.get("num_stages"))
                would = n % cfg[1] == 0 and cfg in FULL_N_TILES
                C["mm_would_full_n"] += would
                key = f"m{m} n{n} k{k} tile{'x'.join(map(str, cfg))} full_n={int(full)} would={int(would)}"
                SHAPES["mm"][key] = SHAPES["mm"].get(key, 0) + 1
        except Exception as exc:
            obs["mm_count_err"] = repr(exc)[:300]
        return _run(self, *args, **kw)
    JITFunction.run = run
    from core.inference import diffusion as dmod
    from core.inference.diffusion import get_diffusion_backend, resolve_model_kind
    from core.inference.diffusion_engine_router import begin_load_on, select_and_activate_engine
    from core.inference import diffusion_int8_attention_triton as tr
    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference import diffusion_int8_attention as ia
    obs.update({"tree": os.path.realpath(dmod.__file__), "torch": torch.__version__, "hip": torch.version.hip,
                "platform": sys.platform, "has_full_n": hasattr(rdna, "_FULL_N"),
                "full_n_flag": getattr(rdna, "_FULL_N", None), "inline_flag": getattr(ia, "RDNA_INLINE_TAIL", None)})
    _launch = tr._launch
    def launch(kernel, plan, name, tensors):
        if name == "attn" and not _compiling():
            try:
                meta, args = plan.get("attn_meta") or {}, plan.get("attn_args") or ()
                sq, sk = args[0], args[1]
                C["attn"] += 1
                inl = bool(meta.get("INLINE_TAIL", False))
                C["attn_inline"] += inl
                ragged = not meta.get("EVEN_K", True)
                C["attn_ragged"] += ragged
                would = bool(ragged and sk < 8000 and (meta.get("BM"), meta.get("BN"), meta.get("D")) == (64, 32, 128)
                             and meta.get("K_TILE") and not meta.get("V_BLK"))
                C["attn_would_inline"] += would
                key = (f"sq{sq} sk{sk} BM{meta.get('BM')} BN{meta.get('BN')} D{meta.get('D')} PV{meta.get('PV_MODE')} "
                       f"KT{meta.get('K_TILE')} VB{meta.get('V_BLK')} even={int(not ragged)} inline={int(inl)} would={int(would)}")
                SHAPES["attn"][key] = SHAPES["attn"].get(key, 0) + 1
            except Exception as exc:
                obs["attn_count_err"] = repr(exc)[:300]
        return _launch(kernel, plan, name, tensors)
    tr._launch = launch
    REPO = "Qwen/Qwen-Image-2.1-Turbo"
    be = get_diffusion_backend()
    kind = resolve_model_kind(None)
    fam = be.validate_load_request(REPO, gguf_filename = None, family_override = None, model_kind = kind, base_repo = None)
    eng = select_and_activate_engine(fam, model_kind = kind)
    t = time.time()
    begin_load_on(eng, lambda: eng.begin_load(REPO, local_files_only = False, hf_token = None, model_kind = kind,
                                              transformer_quant = "int8"))
    while True:
        p = eng.load_progress() or {}
        if (eng.status() or {}).get("loaded"):
            break
        if p.get("error") or p.get("phase") == "error":
            raise RuntimeError(f"load failed: {str(p.get('error'))[-2000:]}")
        if time.time() - t > 3600:
            raise TimeoutError(str(p))
        time.sleep(0.25)
    obs["load_s"] = round(time.time() - t, 1)
    stt = eng.status() or {}
    obs["speed_optims"] = stt.get("speed_optims")
    obs["status"] = {k: v for k, v in stt.items() if isinstance(v, (str, int, float, bool)) or v is None}
    den = eng._state.pipe.transformer
    try:
        a0 = den.transformer_blocks[0].attn
        obs["to_q_type"] = type(a0.to_q).__name__
        obs["n_blocks"] = len(den.transformer_blocks)
    except Exception as exc:
        obs["to_q_err"] = repr(exc)[:300]
    obs["load_counts"] = dict(C)
    ev = {"g": 0, "ev": {}}
    def pre(mod, args, kwargs = None):
        x = torch.cuda.Event(enable_timing = True); x.record(); ev["ev"].setdefault(ev["g"], []).append(x)
    den.register_forward_pre_hook(pre)
    out = []
    for g in range(1, gens + 1):
        ev["g"] = g
        c0 = dict(C)
        SHAPES["mm"].clear(); SHAPES["attn"].clear()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        res = eng.generate(prompt = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light",
                           width = 1024, height = 1024, steps = 8, guidance = 1.0, seed = 100 + g)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
        evs = ev["ev"].get(g, [])
        dts = [evs[i].elapsed_time(evs[i + 1]) for i in range(len(evs) - 1)]
        img = res["images"][0]
        if not hasattr(img, "save"):
            import base64, io
            from PIL import Image
            if isinstance(img, str):
                img = base64.b64decode(img.split(",", 1)[-1])
            img = Image.open(io.BytesIO(img))
        img = img.convert("RGB")
        img.save(out_path[:-5] + f"_g{g}.png")
        rec = {"gen": g, "wall_s": round(wall, 3), "calls": len(evs), "step_ms": [round(d, 1) for d in dts],
               "step_ms_med": round(st.median(dts), 1) if dts else None,
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "sha": hashlib.sha256(img.tobytes()).hexdigest(),
               "counts": {k: C[k] - c0[k] for k in C},
               "mm_shapes": dict(SHAPES["mm"]), "attn_shapes": dict(SHAPES["attn"])}
        out.append(rec)
        obs["gens"] = out
        save()
    obs["status_after"] = {k: v for k, v in (eng.status() or {}).items() if isinstance(v, (str, int, float, bool)) or v is None}
    obs["ok"] = True
except BaseException as exc:
    obs["error"] = repr(exc)[:2000]
    obs["traceback"] = traceback.format_exc()[-5000:]
save()
'''


def child(code: str, args: list, work: Path, tag: str, extra_env: dict, timeout: int = 3600,
          foreign: bool = False) -> dict:
    out = work / f"{tag}.json"
    script = work / f"{tag}_child.py"
    script.write_text(code, encoding = "utf-8")
    env = dict(os.environ)
    for k in TOKEN_VARS:
        env.pop(k, None)
    for k in ("UNSLOTH_RDNA_MM_FULL_N", "UNSLOTH_RDNA_ATTN_INLINE_TAIL"):
        env.pop(k, None)
    env.update(extra_env)
    if foreign:
        # a sibling state's tree: off this state's PYTHONPATH and import audit (the arm imports by path)
        env.pop("PYTHONPATH", None)
        env.pop("AMD_CI_AUDIT_DIR", None)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", str(script), *args, str(out)], capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", env = env, timeout = timeout)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    rec = {"tag": tag, "rc": rc, "wall": round(time.time() - t0, 1), "tail": tail}
    try:
        rec.update(json.loads(out.read_text(encoding = "utf-8")))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"no result: {exc}"[:300]
    return rec


def image_diffs(work: Path, arms: list) -> dict:
    """max / mean abs uint8 difference of every PNG against the first base arm's PNG of the same seed."""
    try:
        import numpy as np
        from PIL import Image
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}
    ref = {}
    for r in arms:
        if r.get("variant") == "B" and r.get("ok"):
            for x in r.get("gens") or []:
                ref.setdefault(x["gen"], work / f"{r['tag']}_g{x['gen']}.png")
    res = {}
    for r in arms:
        if not r.get("ok"):
            continue
        for x in r.get("gens") or []:
            p, q = work / f"{r['tag']}_g{x['gen']}.png", ref.get(x["gen"])
            if q is None or not p.exists():
                continue
            a = np.asarray(Image.open(p).convert("RGB"), dtype = np.int16)
            b = np.asarray(Image.open(q).convert("RGB"), dtype = np.int16)
            d = np.abs(a - b)
            res[f"{r['tag']}_g{x['gen']}"] = {"max": int(d.max()), "mean": round(float(d.mean()), 4),
                                               "frac_diff": round(float((d > 0).mean()), 6)}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--order", default = "BMAAMBBAM")
    ap.add_argument("--gens", type = int, default = 3)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    work = out.parent / f"r9r8_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "platform": sys.platform}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    try:
        import torch
        obs["torch"], obs["hip"] = torch.__version__, getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if obs["gpu"] else None
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    save()
    if a.state == "head":
        base_tree = str(Path(a.checkout).resolve().parent / "base" / "studio" / "backend")
        root = Path(os.environ.get("RUNNER_TEMP") or out.parent) / "r9r8_hf"
        os.environ["HF_HOME"] = str(root)
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
        os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
        os.environ.pop("CI", None)
        trees = {"B": base_tree, "M": backend, "A": backend}
        obs["arms"] = []
        plan = [(v, 2, "warm") for v in "BMA"] + [(v, a.gens, "timed") for v in a.order]
        for i, (v, gens, rnd) in enumerate(plan):
            r = child(ARM_CHILD, [trees[v], str(gens)], work, f"arm{i:02d}_{v}", VARIANT_ENV[v], 3600,
                      foreign = v == "B")
            r.update({"variant": v, "round": rnd})
            obs["arms"].append(r)
            save()
            if rnd == "warm" and not r.get("ok"):
                obs["stopped"] = f"warm arm {v} failed"
                break
        obs["image_diffs"] = image_diffs(work, obs["arms"])
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
