#!/usr/bin/env python3
"""Probe (codex r8 round 10, r8-010-2): a transient Triton HIP allocation failure
(`Triton Error [HIP]: Code: 2, Messsage: out of memory`) in the ROCm Triton Conv3d router must not leave the Wan VAE
on MIOpen for good. Observe only, writes JSON to --out.

Head state only (the base state records its environment). Real Wan 2.2 TI2V-5B VAE (public, bf16), Studio's
diffusion_rocm_triton_conv3d.install() with the default prebuild gate (cold calls queue variants for a spawn child).
Each arm is a fresh process with its own fresh conv3d manifest (TRITON_CACHE_DIR per arm; the Triton binary cache is
copied from a warm-up arm of the same tree, without the manifest dir, so children rebuild verdicts, not binaries).
Injection: the vendored kernel's conv3d raises the exact HIP code-2 RuntimeError once, at
  sc_child  the self-check in the prebuild child,   variant   a variant build in the prebuild child,
  sc_live   the in-process self-check,              live      a routed live call (after routing is steady),
  none      control.
Every arm decodes until routing is steady; sc_child / variant arms get a follow-up process on the same cache (does
the outcome persist). Arms run base (B, sibling checkout) and head (H) interleaved.

  python r8_010_2_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")

ARM_CHILD = r'''
import os, sys
sys.path.insert(0, os.environ["ARM_BACKEND"])
POINT = os.environ.get("ARM_POINT", "none")
MSG = "Triton Error [HIP]: Code: 2, Messsage: out of memory"
ARMED = [POINT != "live"]
FIRED = []
if POINT != "none":
    from core.inference.rocm_triton_conv3d import conv3d as _K
    _orig = _K.conv3d
    _child = __name__ != "__main__"
    def _inject(*a, **k):
        # one shot per arm across processes: a later prebuild child is a fresh process
        if not FIRED and ARMED[0] and not os.listdir(os.environ["ARM_MARKS"]):
            caller = sys._getframe(1).f_code.co_name
            hit = (
                (POINT == "sc_child" and _child and caller == "_selfcheck")
                or (POINT == "variant" and _child and caller == "_prebuild_child_run")
                or (POINT == "sc_live" and not _child and caller == "_selfcheck")
                or (POINT == "live" and not _child and caller == "_conv_forward")
            )
            if hit:
                FIRED.append(caller)
                with open(os.path.join(os.environ["ARM_MARKS"], f"{POINT}.{os.getpid()}"), "w") as f:
                    f.write(caller)
                raise RuntimeError(MSG)
        return _orig(*a, **k)
    _K.conv3d = _inject

if __name__ == "__main__":
    import hashlib, json, time, traceback
    out_path = sys.argv[1]
    os.chdir(os.environ["ARM_BACKEND"])
    obs = {"point": POINT}
    def save():
        open(out_path, "w", encoding = "utf-8").write(json.dumps(obs, default = str))
    try:
        import logging
        import torch
        from core.inference import diffusion_rocm_triton_conv3d as R
        logging.basicConfig(level = logging.INFO, stream = sys.stderr)
        log = logging.getLogger("probe")
        obs.update({"tree": os.path.realpath(R.__file__), "torch": torch.__version__, "hip": torch.version.hip,
                    "arch": torch.cuda.get_device_properties(0).gcnArchName, "has_hip_oom": hasattr(R, "_hip_oom"),
                    "gated": R._gated(), "triton_cache": os.environ.get("TRITON_CACHE_DIR")})
        from diffusers import AutoencoderKLWan
        t = time.time()
        vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder = "vae",
                                               torch_dtype = torch.bfloat16).to("cuda").eval()
        obs["load_s"] = round(time.time() - t, 1)
        obs["installed"] = R.install(vae, log)
        g = torch.Generator(device = "cuda").manual_seed(7)
        z = torch.randn(1, 48, 3, 22, 40, generator = g, device = "cuda", dtype = torch.bfloat16)
        def idle(limit = 1200.0):
            t0 = time.time()
            time.sleep(0.2)
            while time.time() - t0 < limit:
                with R._PB_LOCK:
                    busy = bool(R._PB.get("live") or R._PENDING or R._PB.get("timer") is not None)
                if not busy:
                    return round(time.time() - t0, 1)
                time.sleep(0.5)
            return -1
        decs = []
        def manifest():
            p = R._manifest_path()
            d = R._read_manifest(p) if p else {}
            return {"keys": len(d.get("keys") or []), "selfcheck": d.get("selfcheck"), "refused": len(d.get("refused") or {})}
        def decode(tag):
            c0 = dict(R.COUNTS)
            torch.cuda.synchronize(); t = time.perf_counter()
            err = None
            try:
                with torch.no_grad():
                    y = vae.decode(z).sample
                torch.cuda.synchronize()
            except Exception as exc:
                y, err = None, repr(exc)[:300]
            s = round(time.perf_counter() - t, 3)
            rec = {"tag": tag, "s": s, "err": err, "fired": list(FIRED),
                   **{k: R.COUNTS[k] - c0[k] for k in R.COUNTS if R.COUNTS[k] - c0[k]},
                   "failed_shapes": len(R._FAILED), "refused": len(R._REFUSED), "ready": len(R._READY)}
            if y is not None:
                rec["sha"] = hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16]
            rec["wait_s"] = idle()
            rec["marks"] = sorted(os.listdir(os.environ["ARM_MARKS"]))
            rec["manifest"] = manifest()
            decs.append(rec); obs["decodes"] = decs; save()
            return rec
        i = 0
        while i < 9:
            i += 1
            r = decode(f"d{i}")
            steady = len(decs) >= 2 and decs[-1].get("routed", 0) == decs[-2].get("routed", 0) and not decs[-1].get("fallback_cold") and not decs[-1].get("fallback_memory") and r["wait_s"] >= 0 and not r.get("err")
            if POINT == "live" and not ARMED[0]:
                if steady:
                    ARMED[0] = True  # the next decode's first routed call fails once
                continue
            # main keeps a refused variant cold for good: steady = same routed twice after the injection fired
            same = len(decs) >= 2 and decs[-1].get("routed", 0) == decs[-2].get("routed", 0) and decs[-1].get("fallback_cold", 0) == decs[-2].get("fallback_cold", 0)
            if i >= 4 and same and (FIRED or POINT in ("none",) or r["marks"]):
                break
        obs["final_routed"] = decs[-1].get("routed", 0)
        obs["final_s"] = decs[-1]["s"]
        obs["counts"] = dict(R.COUNTS)
        obs["state_selfcheck"] = {str(k): v for k, v in R._STATE.items() if isinstance(k, tuple) and k[0] == "selfcheck"}
        obs["ok"] = True
    except BaseException as exc:
        obs["error"] = repr(exc)[:2000]
        obs["traceback"] = traceback.format_exc()[-5000:]
    save()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
'''


def child(args: list, work: Path, tag: str, env_extra: dict, timeout: int = 2400, foreign: bool = False) -> dict:
    out = work / f"{tag}.json"
    script = work / f"{tag}_child.py"
    script.write_text(ARM_CHILD, encoding = "utf-8")
    env = dict(os.environ)
    for k in TOKEN_VARS:
        env.pop(k, None)
    if foreign:
        env.pop("PYTHONPATH", None)
        env.pop("AMD_CI_AUDIT_DIR", None)
    env.update(env_extra)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", str(script), *args, str(out)], capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", env = env, timeout = timeout)
        rc, log = r.returncode, (r.stdout + r.stderr)
    except subprocess.TimeoutExpired as exc:
        rc, log = "timeout", str(exc.stdout or "") + str(exc.stderr or "")
    (work / f"{tag}.log").write_text(log, encoding = "utf-8")
    keep = [ln for ln in log.splitlines() if "rocm_triton_conv3d" in ln or "Error" in ln or "prebuild" in ln]
    rec = {"tag": tag, "rc": rc, "wall": round(time.time() - t0, 1), "tail": log[-2500:], "conv_log": keep[-40:]}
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
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    backend = str(Path(a.checkout).resolve() / "studio" / "backend")
    work = out.parent / f"r8_010_2_{a.state}"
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
    if a.state != "head":
        return 0
    root = Path(os.environ.get("RUNNER_TEMP") or out.parent)
    os.environ["HF_HOME"] = str(root / "r8_010_2_hf")
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ.pop("CI", None)
    for k in [k for k in os.environ if k.startswith("TRITON_")]:
        os.environ.pop(k)
    os.environ.pop("UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD", None)
    trees = {"B": str(Path(a.checkout).resolve().parent / "base" / "studio" / "backend"), "H": backend}
    caches = root / "r8_010_2_caches"
    obs["arms"] = []
    plan = [("B", "none", "warm"), ("H", "none", "warm")]
    for j, pt in enumerate(["none", "sc_child", "variant", "sc_live", "live", "none", "none"]):
        for v in ("BH" if j % 2 == 0 else "HB"):
            plan.append((v, pt, "ctrl" if pt == "none" else "inject"))
            if pt in ("sc_child", "variant"):
                plan.append((v, "none", "persist"))
    last_dir: dict = {}
    for i, (v, pt, rnd) in enumerate(plan):
        tag = f"arm{i:02d}_{v}_{pt}_{rnd}"
        cdir = caches / tag
        marks = work / f"{tag}_marks"
        marks.mkdir(parents = True, exist_ok = True)
        if rnd == "persist":
            cdir = last_dir[v]
        elif rnd != "warm":
            src = caches / f"warm_{v}"
            shutil.copytree(src, cdir, ignore = shutil.ignore_patterns("unsloth_vae_prebuild"))
        else:
            cdir = caches / f"warm_{v}"
            cdir.mkdir(parents = True, exist_ok = True)
        last_dir[v] = cdir
        env = {"ARM_BACKEND": trees[v], "ARM_POINT": pt, "ARM_MARKS": str(marks), "TRITON_CACHE_DIR": str(cdir)}
        r = child([], work, tag, env, foreign = v == "B")
        r.update({"variant": v, "inject": pt, "round": rnd})
        obs["arms"].append(r)
        save()
        if rnd == "warm" and not r.get("ok"):
            obs["stopped"] = f"warm arm {tag} failed"
            break
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
