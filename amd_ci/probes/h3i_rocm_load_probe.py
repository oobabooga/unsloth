#!/usr/bin/env python3
"""Probe: a MiniMax-H3-Image GGUF load through Studio's native sd.cpp route on a ROCm torch host, and one render.

Per state, against that checkout's own studio/backend, in a fresh Studio home (its own managed sd.cpp tree and
settings, so neither state sees the other's install), on the runner's ROCm torch:
  1. the accelerator the image route asks for (``image_install_accelerator``; head also ``image_build_accelerator``
     for the family), the Windows HIP SDK DLL check, ``predict_engine`` for the GGUF;
  2. ``select_and_activate_engine`` (installs the sd.cpp build it picks): its error, or the engine;
  3. what got installed: binary, install record (repo / tag / asset / accelerator), the family marker check;
  4. only when the engine was activated: download the GGUF, text encoder and VAE (token-free, timed apart), then
     ``begin_load`` until ready (load_s) and one render (render_s), PNG saved and its pixel spread recorded.

Observes only; criteria/h3i_rocm_load.py judges. Writes JSON via --out only. No token is read or sent.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = "unsloth/MiniMax-H3-Image-GGUF"
GGUF = "minimax_h3_image_pruned-Q2_K.gguf"
PROMPT = "a red fox sitting in fresh snow at dawn, soft golden light, highly detailed fur"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")


def worker(checkout: Path, out: Path, art: Path, size: int, steps: int) -> None:
    rec: dict = {"platform": sys.platform, "gguf": GGUF, "size": size, "steps": steps}

    def save():
        out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    backend_dir = checkout / "studio" / "backend"
    sys.path.insert(0, str(backend_dir))
    os.chdir(backend_dir)
    try:
        import logging

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        import torch

        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        rec["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            rec["gpu"] = torch.cuda.get_device_name(0)
            rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        from core.inference import diffusion_engine_router as R
        from core.inference import sd_cpp_backend as S
        from core.inference.diffusion_device import resolve_diffusion_device_target
        from core.inference.diffusion_families import detect_family, sd_cpp_text_encoders_for

        rec["module_file"] = R.__file__
        fam = detect_family(REPO)
        rec["family"] = getattr(fam, "name", None)
        backend = resolve_diffusion_device_target().backend
        rec["torch_backend"] = backend
        rec["image_install_accelerator"] = R.image_install_accelerator(backend)
        if hasattr(R, "image_build_accelerator"):
            rec["image_build_accelerator"] = R.image_build_accelerator(backend, None, fam)
        rec["windows_hip_missing_dlls"] = S.windows_hip_runtime_missing_dlls()
        rec["windows_rocm_build_skipped"] = S.windows_rocm_build_skipped()
        try:
            rec["rocm_runtime_missing_sonames"] = S.rocm_runtime_missing_sonames()
        except Exception as exc:  # noqa: BLE001
            rec["rocm_runtime_missing_sonames"] = f"error: {exc}"
        save()
        try:
            rec["predict_engine"] = R.predict_engine(fam, model_kind = "gguf", gguf_filename = GGUF)
        except Exception as exc:  # noqa: BLE001
            rec["predict_error"] = f"{type(exc).__name__}: {exc}"
        t0 = time.perf_counter()
        engine = None
        try:
            engine = R.select_and_activate_engine(fam, model_kind = "gguf", gguf_filename = GGUF)
            rec["active_engine"] = R.active_engine_name()
        except Exception as exc:  # noqa: BLE001
            rec["select_error"] = f"{type(exc).__name__}: {exc}"
        rec["select_s"] = round(time.perf_counter() - t0, 2)
        binary = S.find_sd_server_binary() or S.find_sd_cpp_binary()
        rec["binary"] = binary
        rec["installed_accelerator"] = S._installed_accelerator_of(binary) if binary else None
        root = S.owning_managed_root(binary) if binary else None
        if root is not None:
            inst = S._installer_module()
            rec["install_record"] = {k: v for k, v in inst.read_install_record(root).items()
                                     if k in ("accelerator", "repo", "tag", "requested_tag", "asset")}
        rec["binary_runs_family"] = bool(binary) and S.sd_cpp_binary_runs_family(binary, fam)
        save()
        if engine is None or rec.get("active_engine") != "sd_cpp" or os.environ.get("H3I_STOP_AFTER_SELECT"):
            return
        from huggingface_hub import hf_hub_download

        files = [(REPO, GGUF)] + [(r, f) for r, f, _flag in sd_cpp_text_encoders_for(fam, REPO, GGUF)]
        if getattr(fam, "sd_cpp_vae", None):
            files.append(tuple(fam.sd_cpp_vae))
        rec["files"] = [f"{r}/{f}" for r, f in files]
        t0 = time.perf_counter()
        for r, f in files:
            hf_hub_download(r, f, token = False)
        rec["download_s"] = round(time.perf_counter() - t0, 2)
        save()
        t0 = time.perf_counter()
        engine.begin_load(REPO, gguf_filename = GGUF, model_kind = "gguf", local_files_only = False)
        deadline = time.time() + 5400
        while True:
            p = engine.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        rec["load_s"] = round(time.perf_counter() - t0, 2)
        st = engine.status() or {}
        rec["status"] = {k: st.get(k) for k in ("repo_id", "family", "model_kind", "gguf_filename", "device",
                                                "sd_accelerator", "accelerator", "engine", "offload_policy")}
        rec["running_binary"] = getattr(getattr(getattr(engine, "_state", None), "server", None), "binary", None) \
            or getattr(getattr(engine, "_engine", None), "binary", None)
        rec["running_accelerator"] = S._installed_accelerator_of(rec["running_binary"])
        save()
        t0 = time.perf_counter()
        res = engine.generate(prompt = PROMPT, width = size, height = size, steps = steps, seed = 1234)
        rec["render_s"] = round(time.perf_counter() - t0, 2)
        images = res.get("images") or []
        rec["n_images"] = len(images)
        if images:
            import base64
            import io

            from PIL import Image

            img = images[0]
            if isinstance(img, (bytes, bytearray)):
                img = Image.open(io.BytesIO(img))
            elif isinstance(img, str):
                img = Image.open(io.BytesIO(base64.b64decode(img.split(",", 1)[-1])))
            img = img.convert("RGB")
            art.mkdir(parents = True, exist_ok = True)
            png = art / "h3i_render.png"
            img.save(png)
            import numpy as np

            arr = np.asarray(img, dtype = np.float32)
            rec["image"] = {"path": str(png), "size": list(img.size), "mean": float(arr.mean()),
                            "std": float(arr.std())}
        try:
            engine.unload()
        except Exception as exc:  # noqa: BLE001
            rec["unload_error"] = repr(exc)
    except Exception as exc:  # noqa: BLE001
        rec["probe_error"] = f"{type(exc).__name__}: {exc}"
        rec["traceback"] = traceback.format_exc()[-4000:]
    finally:
        save()


# The sonames the upstream Linux ROCm sd.cpp build needs from the host (it bundles no HIP runtime).
HOST_ROCM_SONAMES = ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5")


def host_rocm_dirs() -> dict:
    """A host with ROCm 7 userspace on the loader path, arranged from the ROCm libraries the venv's torch wheels ship
    (this runner has no /opt/rocm): directories holding each soname, searched under sys.prefix."""
    found: dict = {}
    for root, _dirs, files in os.walk(sys.prefix):
        for name in HOST_ROCM_SONAMES:
            if name in files and name not in found:
                found[name] = root
        if len(found) == len(HOST_ROCM_SONAMES):
            break
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--size", type = int, default = 1024)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--timeout", type = int, default = 7200)
    ap.add_argument("--worker", action = "store_true")
    ap.add_argument("--no-host-rocm", action = "store_true",
                    help = "Linux: leave the loader path alone (default: put the venv's ROCm 7 libraries on it)")
    a = ap.parse_args()
    checkout = Path(a.checkout).resolve()
    out = Path(a.out).resolve()
    art = out.parent / f"h3i_{a.state}"
    if a.worker:
        worker(checkout, out, art, a.size, a.steps)
        return 0
    tmp = Path(os.environ.get("RUNNER_TEMP") or out.parent)
    env = dict(os.environ)
    for k in TOKEN_VARS:
        env.pop(k, None)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["UNSLOTH_STUDIO_HOME"] = str(tmp / f"h3i_home_{a.state}")
    env["PYTHONUNBUFFERED"] = "1"
    env["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
    Path(env["UNSLOTH_STUDIO_HOME"]).mkdir(parents = True, exist_ok = True)
    if sys.platform.startswith("linux") and not a.no_host_rocm:
        found = host_rocm_dirs()
        dirs = list(dict.fromkeys(found.values()))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH")
                                                        else []))
        host_rocm = {"sonames": found, "ld_library_path": env["LD_LIBRARY_PATH"]}
    else:
        host_rocm = None
    wout = out.parent / f"h3i_worker_{a.state}.json"
    log = out.parent / f"h3i_worker_{a.state}.log"
    rec: dict = {"state": a.state, "studio_home": env["UNSLOTH_STUDIO_HOME"], "host_rocm": host_rocm}
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run([sys.executable, "-u", __file__, "--worker", "--state", a.state, "--checkout",
                                 str(checkout), "--out", str(wout), "--size", str(a.size), "--steps",
                                 str(a.steps)], stdout = fh, stderr = subprocess.STDOUT, env = env,
                                timeout = a.timeout).returncode
        rec["worker_rc"] = rc
    except subprocess.TimeoutExpired:
        rec["worker_rc"] = None
        rec["probe_error"] = f"worker timed out after {a.timeout} s"
    rec["worker_wall_s"] = round(time.time() - t0, 1)
    if wout.is_file():
        try:
            rec.update(json.loads(wout.read_text(encoding = "utf-8")))
        except Exception as exc:  # noqa: BLE001
            rec["probe_error"] = f"worker JSON: {exc}"
    else:
        rec.setdefault("probe_error", "worker wrote no JSON")
    try:
        lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
        rec["log_mirror_vulkan"] = [x[:400] for x in lines if "mirror_vulkan" in x or "falling back to" in x
                                    or "lacks the MiniMax-H3" in x][:20]
        rec["log_tail"] = [x[:400] for x in lines[-40:]]
    except OSError:
        pass
    out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
