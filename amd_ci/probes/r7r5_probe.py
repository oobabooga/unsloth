#!/usr/bin/env python3
"""Probe (codex r7 round 5; LTX part from r8 round 2): observe only, writes JSON to --out.

  --part ltx   Windows ROCm: LTX-2.x video VAE (Studio's _VIDEO_VAE_CONFIG, seeded random weights, no download),
               Studio's noclone + per-tap installs from this state's checkout, untiled decode of a seeded latent.
               A smoke size first (harness check), then the target size in 3 fresh processes. Per process: first and
               warm decode seconds, peak allocated / reserved bytes, output sha256, per-tap and LTX-edge call counts.
  --part q21   Linux ROCm, 5-2: microbenchmark of the Qwen-Image-2.1 eager q/k RMSNorm + RoPE kernel at the 1024^2
               shapes (both row mappings in the head tree, byte compare), then in the head state only, fresh-process
               Studio renders of Qwen-Image-2.1-Turbo 1024^2 x 8 steps from the base tree (sibling checkout) and the
               head tree: one untimed warm-up each, then B H H B B H, 3 renders per process. Per render: denoiser
               step times (CUDA events), image sha256, fused / solo kernel launch counts.

  python r7r5_probe.py --state head --checkout states/head --out obs_head.json --part q21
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

LTX_CHILD = r'''
import hashlib, json, sys, time, types
backend, lat, dtype_name, out_path = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, backend)
import torch
from diffusers import AutoencoderKLLTX2Video
from core.inference import video_vae_rocm_pertap as P
from core.inference.video_ltx2 import _VIDEO_VAE_CONFIG
res = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "pertap_file": P.__file__,
       "has_edges": hasattr(P, "ltx_edge_calls")}
import diffusers
res["diffusers"] = diffusers.__version__
dtype = getattr(torch, dtype_name)
cfg = {k: v for k, v in dict(_VIDEO_VAE_CONFIG).items() if not k.startswith("_")}
torch.manual_seed(0)
vae = AutoencoderKLLTX2Video(**cfg).eval()
vae = vae.to("cuda", dtype)
vae.use_tiling = False
try:
    from core.inference.diffusion_vae_noclone import install_on_pipe as nc
    res["noclone"] = nc(types.SimpleNamespace(vae = vae))
except Exception as exc:
    res["noclone_error"] = repr(exc)[:300]
res["pertap_installed"] = P.install(vae)
_isel = torch.Tensor.index_select
GATHERS = [0]
def _count_isel(self, *a, **k):
    GATHERS[0] += 1
    return _isel(self, *a, **k)
torch.Tensor.index_select = _count_isel
g = torch.Generator().manual_seed(1)
z = torch.randn(*lat, generator = g).to("cuda", dtype)
runs = []
with torch.inference_mode():
    for i in range(2):
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        c0, e0, g0 = P.pertap_calls(vae), (P.ltx_edge_calls(vae) if res["has_edges"] else 0), GATHERS[0]
        t0 = time.perf_counter()
        y = vae.decode(z, return_dict = False)[0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        h = hashlib.sha256(y.contiguous().view(torch.int16 if y.element_size() == 2 else torch.int32).cpu().numpy().tobytes()).hexdigest()
        runs.append({"s": round(dt, 3), "peak_alloc": torch.cuda.max_memory_allocated(),
                     "peak_reserved": torch.cuda.max_memory_reserved(), "base_alloc": base_alloc,
                     "pertap": P.pertap_calls(vae) - c0,
                     "edges": (P.ltx_edge_calls(vae) if res["has_edges"] else 0) - e0,
                     "gathers": GATHERS[0] - g0,
                     "sha": h, "shape": list(y.shape), "finite": bool(torch.isfinite(y).all())})
        del y
res["runs"] = runs
open(out_path, "w", encoding = "utf-8").write(json.dumps(res))
'''

MICRO_CHILD = r'''
import json, sys
backend, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, backend)
import torch
from core.inference import diffusion_qwenimage21_eager as e
res = {"file": e.__file__, "rocm": e._rocm()}
k = e._kernel()
dev = torch.device("cuda", 0)
fusion = e._fusion(dev) or ("x", "x")
res["fusion"] = fusion
res["has_solo"] = "SOLO_HEADS" in k.arg_names
solos = [0, 32] if res["has_solo"] else [0]
torch.manual_seed(0)
# Qwen-Image-2.1 1024^2: 4096 image tokens (+ text in the joint pass), 32 heads x 128, bf16.
cases = {}
for name, seq, packed in (("img_packed", 4096, True), ("joint_packed", 4096 + 157, True), ("img_plain", 4096, False)):
    heads, dim = 32, 128
    if packed:
        x = torch.randn(1, seq, 3, heads, dim, device = dev, dtype = torch.bfloat16)[:, :, 1]
    else:
        x = torch.randn(1, seq, heads, dim, device = dev, dtype = torch.bfloat16)
    w = (torch.rand(dim, device = dev) + 0.5).to(torch.bfloat16)
    f = torch.view_as_real(torch.polar(torch.ones(seq, dim // 2, device = dev), torch.rand(seq, dim // 2, device = dev) * 6))
    rows = seq * heads
    outs = {}
    def launch(solo, o):
        kw = dict(HALF = dim // 2, ROWS = e._ROWS, REAL_FMA_X = fusion[0] == "x", IMAG_FMA_X = fusion[1] == "x",
                  num_warps = e._WARPS, **e._launch_options())
        if res["has_solo"]:
            kw["SOLO_HEADS"] = solo
        k[((rows + e._ROWS - 1) // e._ROWS,)](x, w, f, o, rows, heads, seq, x.stride(0), x.stride(1), x.stride(2),
                                              f.stride(0), 1e-6, **kw)
    for solo in solos:
        outs[solo] = torch.empty(1, seq, heads, dim, device = dev, dtype = torch.bfloat16)
        for _ in range(20):
            launch(solo, outs[solo])
    torch.cuda.synchronize()
    times = {solo: [] for solo in solos}
    for rnd in range(9):
        for solo in (solos if rnd % 2 == 0 else solos[::-1]):
            s0, s1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
            s0.record()
            for _ in range(100):
                launch(solo, outs[solo])
            s1.record(); torch.cuda.synchronize()
            times[solo].append(s0.elapsed_time(s1) * 10.0)  # us per launch
    c = {}
    for solo in solos:
        t = sorted(times[solo])
        c[f"solo{solo}_us_med"] = round(t[len(t) // 2], 3)
        c[f"solo{solo}_us_all"] = [round(v, 3) for v in times[solo]]
    if len(solos) == 2:
        c["identical"] = bool(torch.equal(outs[0].view(torch.int16), outs[32].view(torch.int16)))
    c["bytes"] = rows * dim * 2 * 2 + seq * dim * 4
    cases[name] = c
res["cases"] = cases
open(out_path, "w", encoding = "utf-8").write(json.dumps(res))
'''

ARM_CHILD = r'''
import hashlib, json, os, statistics as st, sys, time
backend, out_path, gens = sys.argv[1], sys.argv[3], int(sys.argv[2])
os.chdir(backend); sys.path.insert(0, backend)
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch
from core.inference import diffusion as dmod
from core.inference.diffusion import get_diffusion_backend, resolve_model_kind
from core.inference.diffusion_engine_router import begin_load_on, select_and_activate_engine
from core.inference import diffusion_qwenimage21_eager as e
REPO = "Qwen/Qwen-Image-2.1-Turbo"
obs = {"tree": os.path.realpath(dmod.__file__), "torch": torch.__version__, "hip": torch.version.hip}
be = get_diffusion_backend()
kind = resolve_model_kind(None)
fam = be.validate_load_request(REPO, gguf_filename = None, family_override = None, model_kind = kind, base_repo = None)
eng = select_and_activate_engine(fam, model_kind = kind)
t = time.time()
begin_load_on(eng, lambda: eng.begin_load(REPO, local_files_only = False, hf_token = None, model_kind = kind))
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
ev = {"g": 0, "ev": {}}
def pre(mod, args, kwargs = None):
    x = torch.cuda.Event(enable_timing = True); x.record(); ev["ev"].setdefault(ev["g"], []).append(x)
den.register_forward_pre_hook(pre)
out = []
for g in range(1, gens + 1):
    ev["g"] = g
    s0 = dict(e.STATS)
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
    out.append({"gen": g, "wall_s": round(wall, 3), "calls": len(evs), "step_ms": [round(d, 1) for d in dts],
                "step_ms_med": round(st.median(dts), 1) if dts else None,
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "sha": hashlib.sha256(img.tobytes()).hexdigest(),
                "qk_fused": e.STATS["qk_fused"] - s0["qk_fused"],
                "qk_solo": e.STATS.get("qk_solo", 0) - s0.get("qk_solo", 0)})
    obs["gens"] = out
    open(out_path, "w", encoding = "utf-8").write(json.dumps(obs))
obs["ok"] = True
open(out_path, "w", encoding = "utf-8").write(json.dumps(obs))
'''


def child(code: str, args: list, work: Path, tag: str, timeout: int = 2400, foreign: bool = False) -> dict:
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
        rc, tail = r.returncode, (r.stdout + r.stderr)[-2500:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    rec = {"tag": tag, "rc": rc, "wall": round(time.time() - t0, 1)}
    try:
        rec.update(json.loads(out.read_text(encoding = "utf-8")))
    except Exception as exc:  # noqa: BLE001
        rec["error"] = f"no result: {exc}"[:300]
        rec["tail"] = tail
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--part", default = "ltx")
    ap.add_argument("--reps", type = int, default = 3)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    work = out.parent / f"r8r2_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": a.state, "platform": sys.platform, "parts": a.part}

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
    parts = a.part.split(",")
    if "q21" in parts:
        obs["micro"] = child(MICRO_CHILD, [backend], work, "micro", 900)
        save()
        if a.state == "head":
            base_tree = str(Path(a.checkout).resolve().parent / "base" / "studio" / "backend")
            root = Path(os.environ.get("RUNNER_TEMP") or out.parent) / "r7r5_hf"
            os.environ["HF_HOME"] = str(root)
            os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
            os.environ.pop("CI", None)
            trees = {"B": base_tree, "H": backend}
            obs["arms"] = []
            plan = [("B", 1, "warm"), ("H", 1, "warm")] + [(v, 3, "timed") for v in "BHHBBH"]
            for i, (v, gens, rnd) in enumerate(plan):
                r = child(ARM_CHILD, [trees[v], str(gens)], work, f"arm{i:02d}_{v}", 3600, foreign = v == "B")
                r.update({"variant": v, "round": rnd})
                obs["arms"].append(r)
                save()
    if "ltx" in parts:
        # smoke: 512x288x25, nothing crosses 2 GiB; target: 1920x1088x121 (latent 16x34x60), top level 4.0 GB input.
        obs["ltx_smoke"] = child(LTX_CHILD, [backend, json.dumps([1, 128, 4, 9, 16]), "bfloat16"], work, "smoke", 900)
        save()
        if obs["ltx_smoke"].get("rc") == 0:
            # untimed: fills the MIOpen find cache so the first timed process of either state starts warm
            obs["ltx_warm"] = child(LTX_CHILD, [backend, json.dumps([1, 128, 16, 34, 60]), "bfloat16"], work, "warm")
            save()
            reps = []
            for i in range(a.reps):
                reps.append(child(LTX_CHILD, [backend, json.dumps([1, 128, 16, 34, 60]), "bfloat16"], work, f"big{i}"))
                obs["ltx"] = reps
                save()
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
