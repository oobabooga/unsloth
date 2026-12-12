#!/usr/bin/env python3
"""Probe (codex r9 round 6, r6-01): Qwen-Image-2.1 eager QKV helper sharing one RDNA rotation + act quant across
q/k/v. Observe only, writes JSON to --out.

Head state only (the base state records its environment): fresh-process Studio renders of Qwen-Image-2.1-Turbo with
transformer_quant=int8 and speed unset (the default render of an explicit INT8 request), 1024^2 x 8 steps, from the
base tree (sibling checkout) and the head tree.
  count arms (B, H; 2 renders each): rdna.rotq / rdna.w8a8_mm / _rdna_shared calls per render, the eager helper's
    fused q/k count (STATS qk_fused, 2 per attention call in the eager branch), the first block's to_q type.
  timed arms B H H B B H (3 renders each, no counters besides STATS): denoiser step times (CUDA events between
    forward pre-hooks), image sha256 per seed.

  python r9r601_probe.py --state head --checkout states/head --out obs_head.json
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

ARM_CHILD = r'''
import hashlib, json, os, statistics as st, sys, time, traceback
backend, gens, count, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", sys.argv[4]
os.chdir(backend); sys.path.insert(0, backend)
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
obs = {"count": count}
def save():
    open(out_path, "w", encoding = "utf-8").write(json.dumps(obs, default = str))
try:
    import torch
    from core.inference import diffusion as dmod
    from core.inference.diffusion import get_diffusion_backend, resolve_model_kind
    from core.inference.diffusion_engine_router import begin_load_on, select_and_activate_engine
    from core.inference import diffusion_qwenimage21_eager as e
    from core.inference import diffusion_native_w8a8_rdna as rdna
    from core.inference import diffusion_int8_gemm as gemm
    obs.update({"tree": os.path.realpath(dmod.__file__), "torch": torch.__version__, "hip": torch.version.hip,
                "platform": sys.platform})
    C = {"rotq": 0, "mm": 0, "shared": 0, "shared_hit": 0}
    if count:
        _rotq, _mm, _sh = rdna.rotq, rdna.w8a8_mm, gemm._rdna_shared
        def rotq(*a, **k):
            C["rotq"] += 1
            return _rotq(*a, **k)
        def mm(*a, **k):
            C["mm"] += 1
            return _mm(*a, **k)
        def sh(*a, **k):
            C["shared"] += 1
            r = _sh(*a, **k)
            C["shared_hit"] += r is not None
            return r
        rdna.rotq, rdna.w8a8_mm, gemm._rdna_shared = rotq, mm, sh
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
        obs["to_q_rdna_rotated"] = bool(gemm.rdna_native_rotated(a0.to_q))
        obs["to_q_rot_group"] = getattr(a0.to_q, "rot_group", None)
        obs["eager_state"] = str(a0.__dict__.get(e._ATTR))
        obs["n_blocks"] = len(den.transformer_blocks)
    except Exception as exc:
        obs["to_q_err"] = repr(exc)[:300]
    try:
        from diffusers.models.transformers import transformer_qwenimage21 as tmod
        obs["prepare_is_eager"] = bool(getattr(tmod._qwenimage21_prepare_qkv, "__unsloth_q21_eager__", False))
        obs["prepare_name"] = getattr(tmod._qwenimage21_prepare_qkv, "__module__", None)
    except Exception as exc:
        obs["prepare_err"] = repr(exc)[:300]
    ev = {"g": 0, "ev": {}}
    def pre(mod, args, kwargs = None):
        x = torch.cuda.Event(enable_timing = True); x.record(); ev["ev"].setdefault(ev["g"], []).append(x)
    den.register_forward_pre_hook(pre)
    out = []
    for g in range(1, gens + 1):
        ev["g"] = g
        s0, c0 = dict(e.STATS), dict(C)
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
               "qk_fused": e.STATS["qk_fused"] - s0["qk_fused"]}
        if count:
            rec.update({k: C[k] - c0[k] for k in C})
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


def child(code: str, args: list, work: Path, tag: str, timeout: int = 3600, foreign: bool = False) -> dict:
    out = work / f"{tag}.json"
    script = work / f"{tag}_child.py"
    script.write_text(code, encoding = "utf-8")
    env = dict(os.environ)
    for k in TOKEN_VARS:
        env.pop(k, None)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--order", default = "BHHBBH")
    ap.add_argument("--gens", type = int, default = 3)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    work = out.parent / f"r9r601_{a.state}"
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
        root = Path(os.environ.get("RUNNER_TEMP") or out.parent) / "r9r601_hf"
        os.environ["HF_HOME"] = str(root)
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
        os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
        os.environ.pop("CI", None)
        trees = {"B": base_tree, "H": backend}
        obs["arms"] = []
        plan = [("B", 2, "count"), ("H", 2, "count")] + [(v, a.gens, "timed") for v in a.order]
        for i, (v, gens, rnd) in enumerate(plan):
            r = child(ARM_CHILD, [trees[v], str(gens), "1" if rnd == "count" else "0"], work, f"arm{i:02d}_{v}",
                      3600, foreign = v == "B")
            r.update({"variant": v, "round": rnd})
            obs["arms"].append(r)
            save()
            if rnd == "count" and not r.get("ok"):
                obs["stopped"] = f"count arm {v} failed"
                break
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
