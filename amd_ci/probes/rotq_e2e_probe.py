#!/usr/bin/env python3
"""Probe: end-to-end int8 W8A8 render time with the shipped RDNA rotq kernel vs the fast one, on gfx1151 (observes only;
judged by criteria/rotq_e2e.py).

base state: --base-arms fresh processes on origin/main (the shipped kernel, the pixel reference).
head state: --head-arms in ABBA order, fresh process each: `old` = UNSLOTH_NATIVE_INT8_RDNA_ROTQ_FAST=0 (the shipped
kernel, same tree), `new` = the fast kernel. Every arm: load through DiffusionBackend.begin_load (transformer int8,
text encoder bf16), generation 1 warm (compile, tile race), then --gens timed generations; CUDA events on every
denoiser call give steady ms/step (median from step 2); every image's pixel sha256 is kept, and the kernel launches
are counted per path (engagement).

  python rotq_e2e_probe.py --state head --checkout states/head --out obs_head.json -- --model unsloth/flux-3-image-klein
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light"
EDIT_PROMPT = "make it a snowy winter evening, keep the house and the sun"


def _ref_png_b64(i: int, size: int) -> str:
    """A deterministic scene per generation (the loss agent's edit reference)."""
    import base64
    import io

    from PIL import Image, ImageDraw

    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    for y in range(size):
        t = y / size
        d.line([(0, y), (size, y)], fill = (int(80 + 120 * t), int(140 + 60 * t), int(230 - 100 * t)))
    d.rectangle([0, int(size * 0.62), size, size], fill = (60 + 20 * i, 120, 50))
    d.ellipse([int(size * 0.65), int(size * 0.1), int(size * 0.85), int(size * 0.3)], fill = (250, 220, 90))
    d.rectangle([int(size * (0.15 + 0.05 * i)), int(size * 0.4), int(size * (0.4 + 0.05 * i)), int(size * 0.7)],
                fill = (170, 60 + 30 * i, 50))
    b = io.BytesIO()
    im.save(b, format = "PNG", compress_level = 1)
    return base64.b64encode(b.getvalue()).decode("ascii")
KILL = "UNSLOTH_NATIVE_INT8_RDNA_ROTQ_FAST"


def run_arm(a, out: Path) -> int:
    obs: dict = {"arm": a.arm}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        backend = Path(a.checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import torch

        from core.inference import diffusion_native_w8a8_rdna as R
        from core.inference.diffusion import DiffusionBackend

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                    "module": R.__file__, "kill_env": os.environ.get(KILL)})
        try:
            import triton
            obs["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            obs["triton"] = repr(e)
        counts = {}
        for name in ("_launch_rotq", "_launch_rotq_fast"):
            fn = getattr(R, name, None)
            if fn is None:
                continue

            def wrap(*args, _fn = fn, _name = name, **kw):
                counts[_name] = counts.get(_name, 0) + 1
                return _fn(*args, **kw)

            setattr(R, name, wrap)
        eng = DiffusionBackend()
        t = time.time()
        eng.begin_load(a.model, local_files_only = False, transformer_quant = "int8", text_encoder_quant = a.te_quant)
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() - t > 2400:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.5)
        obs["load_s"] = round(time.time() - t, 1)
        stt = eng.status() or {}
        obs["status"] = {k: stt.get(k) for k in ("transformer_quant", "quant", "int8_kernel", "w8a8", "compile",
                                                   "speed_optims") if k in stt}
        obs["rdna_state"] = R.state()
        tr = eng._state.pipe.transformer
        ev_state = {"g": 0, "ev": {}}

        def pre(mod, args, kwargs = None):
            ev = torch.cuda.Event(enable_timing = True)
            ev.record()
            ev_state["ev"].setdefault(ev_state["g"], []).append(ev)

        hook = tr.register_forward_pre_hook(pre)
        gens = []
        for g in range(1, a.gens + 2):
            ev_state["g"] = g
            before = dict(counts)
            t = time.time()
            edit = a.arm.startswith("edit")
            kw = dict(prompt = EDIT_PROMPT if edit else PROMPT, width = a.size, height = a.size, steps = a.steps,
                      guidance = a.guidance, seed = 100 + g)
            if edit:
                kw["init_image"] = _ref_png_b64(g, a.size)
                kw["workflow"] = "edit"
            try:
                res = eng.generate(**kw)
            except Exception as e:  # noqa: BLE001 - a failed generation is the observation
                gens.append({"gen": g, "error": f"{type(e).__name__}: {str(e)[:600]}"})
                obs["gens"] = gens
                save()
                continue
            if not res or not res.get("images"):
                gens.append({"gen": g, "error": f"no image: {str(res)[:600]}"})
                obs["gens"] = gens
                save()
                continue
            torch.cuda.synchronize()
            wall = time.time() - t
            evs = ev_state["ev"].get(g, [])
            dts = [evs[i].elapsed_time(evs[i + 1]) for i in range(len(evs) - 1)]
            img = res["images"][0]
            rec = {"gen": g, "s_per_image": round(wall, 3), "calls": len(evs), "step_ms": [round(d, 2) for d in dts],
                   "steady_ms_from2": round(st.median(dts[2:]), 2) if len(dts) > 3 else None,
                   "pix_sha": hashlib.sha256(img.convert("RGB").tobytes()).hexdigest(),
                   "launches": {k: counts.get(k, 0) - before.get(k, 0) for k in counts}}
            if g in (1, a.gens + 1):
                try:
                    img.save(out.with_name(f"img_{a.arm}_g{g}.png"))
                except Exception as e:  # noqa: BLE001
                    rec["img_err"] = repr(e)
            gens.append(rec)
            obs["gens"] = gens
            save()
        hook.remove()
        obs["launch_counts"] = counts
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-6000:]
    save()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm", default = None)
    ap.add_argument("--model", default = "unsloth/flux-3-image-klein")
    ap.add_argument("--steps", type = int, default = 16)
    ap.add_argument("--guidance", type = float, default = 1.0)
    ap.add_argument("--size", type = int, default = 1024)
    ap.add_argument("--gens", type = int, default = 2)
    ap.add_argument("--base-arms", default = "base")
    ap.add_argument("--head-arms", default = "old,new,new,old,old,new")
    ap.add_argument("--oracle", action = "store_true")
    ap.add_argument("--te-quant", default = "none")
    ap.add_argument("--skip-transformer", action = "store_true", help = "pre-fetch all but transformer/ (hosted int8)")
    ap.add_argument("--allow", default = "*.json,transformer/*,text_encoder/*,vae/*,tokenizer/*,scheduler/*")
    a = ap.parse_args()
    out = Path(a.out)
    if a.arm:
        return run_arm(a, out)
    obs: dict = {"state": a.state, "model": a.model, "steps": a.steps, "arms": [], "errors": []}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    work = out.parent / f"e2e_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    if os.environ.get("RUNNER_TEMP"):
        os.environ["HF_HOME"] = os.path.join(os.environ["RUNNER_TEMP"], "rotq_hf_home")
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    os.environ.pop("CI", None)
    os.environ.pop("HF_TOKEN", None)
    try:
        from huggingface_hub import snapshot_download

        t = time.time()
        allow = [p for p in a.allow.split(",") if not (a.skip_transformer and p.startswith("transformer"))]
        snapshot_download(a.model, allow_patterns = allow)
        obs["download_s"] = round(time.time() - t, 1)
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"download: {e!r}")
    save()
    if a.oracle and a.state == "head":
        # kernel oracle (head tree): every family shape bit for bit vs rotq_rows, then a small set with the
        # compiled-ours and Inductor arms
        here = Path(__file__).resolve().parent
        backend = str(Path(a.checkout).resolve() / "studio" / "backend")
        obs["oracle"] = []
        for tag, extra in (("full", ["--no-inductor", "--no-compile-ours", "--repeats", "3"]),
                           ("small", ["--spec-arg", "small=1", "--inductor-config", "emulate_precision_casts=True"])):
            od = out.parent / f"oracle_{tag}"
            cmd = [sys.executable, str(here / "kernel_oracle.py"), str(here / "oracle_spec_rotq.py"), "--spec-arg",
                   f"backend={backend}", "--spec-arg", f"oracle_dir={here}", "--out", str(od)] + extra
            t = time.time()
            with open(out.parent / f"oracle_{tag}.log", "w", encoding = "utf-8") as lf:
                try:
                    rc = subprocess.run(cmd, stdout = lf, stderr = subprocess.STDOUT, timeout = 1500).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            rec = {"tag": tag, "rc": rc, "s": round(time.time() - t, 1)}
            try:
                rec["log_tail"] = (out.parent / f"oracle_{tag}.log").read_text(encoding = "utf-8",
                                                                                errors = "replace").splitlines()[-60:]
            except Exception:  # noqa: BLE001
                pass
            obs["oracle"].append(rec)
            save()
    arms = (a.base_arms if a.state == "base" else a.head_arms).split(",")
    for i, arm in enumerate(arms):
        ao = work / f"arm{i}_{arm}.json"
        log = work / f"arm{i}_{arm}.log"
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env.pop(KILL, None)
        if arm == "old":
            env[KILL] = "0"
        t = time.time()
        cmd = [sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout", a.checkout, "--out",
               str(ao), "--arm", f"{arm}", "--te-quant", a.te_quant, "--model", a.model, "--steps", str(a.steps), "--guidance",
               str(a.guidance), "--size", str(a.size), "--gens", str(a.gens)]
        with open(log, "w", encoding = "utf-8") as lf:
            try:
                rc = subprocess.run(cmd, env = env, stdout = lf, stderr = subprocess.STDOUT, timeout = 2700).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"i": i, "arm": arm, "rc": rc, "wall_s": round(time.time() - t, 1)}
        try:
            rec.update(json.loads(ao.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"no arm json: {e!r}"
        try:
            rec["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace").splitlines()[-40:]
        except Exception:  # noqa: BLE001
            pass
        obs["arms"].append(rec)
        save()
    obs["verdict"] = "ok" if arms and all(r.get("verdict") == "ok" for r in obs["arms"]) else "incomplete"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
