#!/usr/bin/env python3
"""Probe: two ROCm speed defaults in Studio diffusion on gfx1151 (observes only; judged by criteria/rspeed.py).

  vae:<fam>  2D VAE layout. Head keeps a 2D VAE contiguous on ROCm; arm K sets UNSLOTH_DIFFUSION_ROCM_VAE_CHANNELS_LAST=1
             (main's channels_last). speed_mode=eager (the VAE prep every non-off tier runs; DiT decode stays eager in
             default too).
  fp8        FLUX.2 klein 4B with transformer_quant=fp8 and speed unset (Auto). Head promotes it to eager; arm K sets
             UNSLOTH_DIFFUSION_ROCM_FP8_AUTO_EAGER=0 (main's `off`). Arm HC = head eager with the channels_last VAE,
             compared byte for byte with main's explicit `eager` tier (base arm E).

Each arm is a FRESH process: Studio load, gen 1 + --gens repeats at fixed seeds, denoiser step times (CUDA events on
the denoiser's forward), the VAE decode wall per render (synchronised) and a micro loop of 5 decodes of the first
render's latent on the VAE as Studio prepared it. Head arms run interleaved (H K K H H K per scenario) after one
untimed warm-up of each variant; base runs one arm per scenario (identity reference for K)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
import traceback
from pathlib import Path

SCEN = {
    "vae:klein": {"repo": "unsloth/FLUX.2-klein-4B", "size": 1024, "steps": 4, "guidance": 1.0, "speed": "eager"},
    "vae:zimage": {"repo": "Tongyi-MAI/Z-Image-Turbo", "size": 1024, "steps": 8, "guidance": 0.0, "speed": "eager"},
    "vae:sdxl": {"repo": "stabilityai/sdxl-turbo", "size": 512, "steps": 4, "guidance": 0.0, "speed": "eager"},
    "fp8": {"repo": "unsloth/FLUX.2-klein-4B", "size": 1024, "steps": 4, "guidance": 1.0, "speed": None, "quant": "fp8"},
}
VAE_ENV = "UNSLOTH_DIFFUSION_ROCM_VAE_CHANNELS_LAST"
FP8_ENV = "UNSLOTH_DIFFUSION_ROCM_FP8_AUTO_EAGER"
PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
ERR_RE = re.compile(r"hipError|HIP error|Memory access fault|Segmentation fault|core dumped|MIOpen\(HIP\): Error|"
                    r"illegal memory|HSA_STATUS_ERROR|Traceback", re.I)


def _save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent = 1, default = str), encoding = "utf-8")


def _scalar(d) -> dict:
    return {k: v for k, v in (d or {}).items() if isinstance(v, (str, int, float, bool)) or v is None}


def _sha_img(img) -> str:
    return hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()


def _vae_layout(vae) -> str:
    import torch
    for m in vae.modules():
        if isinstance(m, torch.nn.Conv2d) and m.weight.dim() == 4:
            w = m.weight
            if w.is_contiguous():
                return "contiguous"
            if w.is_contiguous(memory_format = torch.channels_last):
                return "channels_last"
            return "other"
    return "no-conv2d"


# ---------------------------------------------------------------- arm side
def arm(a, out: Path) -> None:
    sc = SCEN[a.scenario]
    obs: dict = {"arm": a.arm, "scenario": a.scenario, "pid": os.getpid(), "env_vae": os.environ.get(VAE_ENV),
                 "env_fp8": os.environ.get(FP8_ENV), "speed_req": a.speed or sc["speed"]}
    try:
        backend_dir = Path(a.checkout).resolve() / "studio" / "backend"
        os.chdir(backend_dir)
        sys.path.insert(0, str(backend_dir))
        os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
        import torch
        from core.inference import diffusion as dmod
        from core.inference.diffusion import get_diffusion_backend, resolve_model_kind
        from core.inference.diffusion_engine_router import begin_load_on, select_and_activate_engine

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                    "tree": os.path.realpath(dmod.__file__)})
        be = get_diffusion_backend()
        kind = resolve_model_kind(None)
        fam = be.validate_load_request(sc["repo"], gguf_filename = None, family_override = None, model_kind = kind,
                                       base_repo = None)
        eng = select_and_activate_engine(fam, model_kind = kind)
        obs["family"] = getattr(fam, "name", str(fam))
        kw = {"local_files_only": False, "hf_token": None, "model_kind": kind}
        speed = a.speed or sc["speed"]
        if speed:
            kw["speed_mode"] = speed
        if sc.get("quant"):
            kw["transformer_quant"] = sc["quant"]
        t = time.time()
        begin_load_on(eng, lambda: eng.begin_load(sc["repo"], **kw))
        while True:
            p = eng.load_progress() or {}
            stt = eng.status() or {}
            if stt.get("loaded"):
                break
            if p.get("error") or p.get("phase") == "error":
                raise RuntimeError(f"load failed: {str(p.get('error'))[-2000:]}")
            if time.time() - t > 3000:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.25)
        obs["load_s"] = round(time.time() - t, 2)
        stt = eng.status() or {}
        obs["status"] = _scalar(stt)
        obs["speed_optims"] = stt.get("speed_optims")
        pipe = eng._state.pipe
        vae = pipe.vae
        obs["vae_class"] = type(vae).__name__
        obs["vae_dtype"] = str(getattr(vae, "dtype", None))
        obs["vae_layout"] = _vae_layout(vae)
        den = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        ev = {"g": 0, "ev": {}}

        def pre(mod, args, kwargs = None):
            e = torch.cuda.Event(enable_timing = True)
            e.record()
            ev["ev"].setdefault(ev["g"], []).append(e)

        hook = den.register_forward_pre_hook(pre)
        decoder = getattr(vae, "decoder", None)
        dec = {"g": 0, "t": {}, "t0": None, "args": None, "kwargs": None}

        def dpre(mod, args, kwargs):
            if dec["args"] is None:
                dec["args"] = tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args)
                dec["kwargs"] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}
            torch.cuda.synchronize()
            dec["t0"] = time.perf_counter()

        def dpost(mod, args, kwargs, output):
            torch.cuda.synchronize()
            dec["t"].setdefault(dec["g"], []).append(time.perf_counter() - dec["t0"])

        dhooks = [decoder.register_forward_pre_hook(dpre, with_kwargs = True),
                  decoder.register_forward_hook(dpost, with_kwargs = True)] if decoder is not None else []
        gens = []
        for g in range(1, a.gens + 2):
            ev["g"] = dec["g"] = g
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            res = eng.generate(prompt = PROMPT, width = sc["size"], height = sc["size"], steps = sc["steps"],
                               guidance = sc["guidance"], seed = 100 + g)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            evs = ev["ev"].get(g, [])
            dts = [evs[i].elapsed_time(evs[i + 1]) for i in range(len(evs) - 1)]
            img = res["images"][0]
            if not hasattr(img, "save"):
                import base64
                import io
                from PIL import Image
                if isinstance(img, str):
                    img = base64.b64decode(img.split(",", 1)[-1])
                img = Image.open(io.BytesIO(img))
            img = img.convert("RGB")
            png = out.with_name(f"img_{a.arm}_g{g}.png")
            img.save(png)
            gens.append({"gen": g, "s_per_image": round(wall, 4), "calls": len(evs),
                         "step_ms": [round(d, 2) for d in dts],
                         "step_ms_med": round(st.median(dts), 2) if dts else None,
                         "decode_s": [round(x, 4) for x in dec["t"].get(g, [])],
                         "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                         "pix_sha": _sha_img(img), "png": png.name})
            obs["gens"] = gens
            _save(out, obs)
        hook.remove()
        for h in dhooks:
            h.remove()
        obs["vae_layout_after"] = _vae_layout(vae)
        obs["status_after"] = _scalar(eng.status() or {})
        if dec["args"] is not None:
            z = dec["args"][0] if dec["args"] and torch.is_tensor(dec["args"][0]) else None
            obs["decoder_in_shape"] = list(z.shape) if z is not None else None
            obs["decoder_in_dtype"] = str(z.dtype) if z is not None else None
            obs["decoder_in_layout"] = ("channels_last" if z is not None and z.dim() == 4 and not z.is_contiguous()
                                        and z.is_contiguous(memory_format = torch.channels_last) else "contiguous")
            times, shas = [], []
            with torch.inference_mode():
                for _ in range(6):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    x = decoder(*dec["args"], **dec["kwargs"])
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                    x = x[0] if isinstance(x, (tuple, list)) else getattr(x, "sample", x)
                    shas.append(hashlib.sha256(x.float().contiguous().cpu().numpy().tobytes()).hexdigest())
            obs["micro_decode_s"] = [round(v, 4) for v in times]
            obs["micro_decode_med_s"] = round(st.median(times[1:]), 4)
            obs["micro_decode_sha"] = shas[-1]
            obs["micro_decode_stable"] = len(set(shas)) == 1
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)[:2000]
        obs["traceback"] = traceback.format_exc()[-6000:]
    _save(out, obs)


# ---------------------------------------------------------------- driver side
def _psnr(x, y):
    import numpy as np
    if x.shape != y.shape:
        return None
    mse = float(np.mean((x.astype("float64") - y.astype("float64")) ** 2))
    return "inf" if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm-run", action = "store_true")
    ap.add_argument("--arm", default = None)
    ap.add_argument("--scenario", default = "vae:klein")
    ap.add_argument("--speed", default = None, help = "arm side: override the scenario's speed_mode")
    ap.add_argument("--gens", type = int, default = 3)
    ap.add_argument("--scenarios", default = "fp8,vae:klein,vae:zimage,vae:sdxl")
    ap.add_argument("--order", default = "H,K,K,H,H,K")
    ap.add_argument("--budget-min", type = float, default = 100)
    ap.add_argument("--arm-timeout", type = int, default = 2400)
    a = ap.parse_args()
    out = Path(a.out)
    if a.arm_run:
        arm(a, out)
        return 0
    t0 = time.time()
    root = Path(os.environ.get("RUNNER_TEMP") or out.parent) / "rspeed"
    root.mkdir(parents = True, exist_ok = True)
    work = out.parent / f"rspeed_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    os.environ["HF_HOME"] = str(root / "hf_home")
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    for k in ("CI",) + TOKEN_VARS + (VAE_ENV, FP8_ENV):
        os.environ.pop(k, None)
    scen = [s for s in a.scenarios.split(",") if s]
    obs: dict = {"state": a.state, "scenarios": scen, "scen": {s: SCEN[s] for s in scen}, "arms": [], "errors": [],
                 "python": sys.executable}
    _save(out, obs)

    def run_arm(idx: int, s: str, variant: str, rnd: str, gens: int) -> None:
        label = f"a{idx:02d}_{a.state}_{s.replace(':', '-')}_{variant}"
        ao = work / f"{label}.json"
        log = work / f"{label}.log"
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        speed = None
        if variant == "K" and s.startswith("vae:"):
            env[VAE_ENV] = "1"
        if variant == "K" and s == "fp8":
            env[FP8_ENV] = "0"
        if variant == "HC":
            env[VAE_ENV] = "1"
        if variant == "E":
            speed = "eager"
        cmd = [sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout", a.checkout,
               "--out", str(ao), "--arm-run", "--arm", label, "--scenario", s, "--gens", str(gens)]
        if speed:
            cmd += ["--speed", speed]
        t = time.time()
        with open(log, "w", encoding = "utf-8") as lf:
            try:
                rc = subprocess.run(cmd, env = env, stdout = lf, stderr = subprocess.STDOUT,
                                    timeout = a.arm_timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"i": idx, "scenario": s, "variant": variant, "round": rnd, "rc": rc,
               "wall_s": round(time.time() - t, 1), "label": label}
        try:
            rec.update(json.loads(ao.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["verdict"] = "error"
            rec["error"] = f"no arm json: {e!r}"
        try:
            lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
            rec["err_lines"] = [ln[:300] for ln in lines if ERR_RE.search(ln)][:20]
            rec["speed_lines"] = [ln[:300] for ln in lines if "diffusion.speed" in ln or "channels_last" in ln][:20]
            rec["log_tail"] = lines[-25:]
        except Exception:  # noqa: BLE001
            pass
        obs["arms"].append(rec)
        _save(out, obs)

    plan = []
    if a.state == "base":
        for s in scen:
            plan.append((s, "B", "timed", a.gens))
            if s == "fp8":
                plan.append((s, "E", "timed", a.gens))
    else:
        for s in scen:
            plan.append((s, "H", "warmup", 0))
            plan.append((s, "K", "warmup", 0))
            plan += [(s, v, "timed", a.gens) for v in a.order.split(",") if v]
            if s == "fp8":
                plan.append((s, "HC", "timed", a.gens))
    for idx, (s, v, rnd, gens) in enumerate(plan):
        if (time.time() - t0) / 60 > a.budget_min:
            obs["errors"].append(f"budget: skipped {s}:{v} and later")
            break
        run_arm(idx, s, v, rnd, gens)
    try:
        import numpy as np
        from PIL import Image
        ref: dict = {}
        for r in obs["arms"]:
            if r.get("round") != "timed" or r.get("verdict") != "ok":
                continue
            key = (r["scenario"], "fp8E" if r["variant"] in ("E", "HC") else "x")
            for g in r.get("gens") or []:
                arr = np.asarray(Image.open(work / g["png"]).convert("RGB"))
                first = ref.setdefault(key, {}).setdefault(g["gen"], (r["label"], arr))
                g["psnr_vs_first"] = _psnr(arr, first[1])
                g["first_label"] = first[0]
    except Exception as e:  # noqa: BLE001
        obs["errors"].append(f"psnr: {e!r}")
    timed = [r for r in obs["arms"] if r.get("round") == "timed"]
    obs["verdict"] = "ok" if timed and all(r.get("verdict") == "ok" for r in timed) else "incomplete"
    obs["total_min"] = round((time.time() - t0) / 60, 1)
    _save(out, obs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
