#!/usr/bin/env python3
"""Probe: Studio's sd.cpp prebuilt pin (base = old pin udcf9aa9, head = new pin ucfeb012) on a gfx1151 host.

Per state, against that checkout's own studio/ tree, in a fresh Studio home (its own managed sd.cpp tree), on the
runner's ROCm torch, with no token. Cells run in order, each in its own try, the JSON saved after every one:
  zi_studio  Z-Image Turbo GGUF through Studio's image route (select_and_activate_engine installs the build it
             picks, begin_load, generate 512 px, 4 steps, seed 42): build installed, load / render seconds, pixels.
  installer  the state's install_sd_cpp_prebuilt.py: --print-asset (auto / rocm / vulkan), then --accelerator vulkan
             into the home (the pinned fork release's Vulkan bundle), sd-cli --version.
  zi_vk      the same Z-Image files, 512 px, 4 steps, seed 42, on that Vulkan sd-cli, twice (A/A determinism).
  h3         MiniMax-H3 video (fl2va Q2_K, 832x480 x 49 frames, 2 steps) on that Vulkan sd-cli: under
             --max-vram CAP (text encoder on CPU, so the cap binds the denoiser), then uncapped (--max-vram -1) as
             the control / reference. Records rc, tiling retry lines, error lines, frame hashes, PSNR capped vs
             uncapped. Also what Studio's H3 video route would ask for here (h3_install_accelerator).

Observes only; criteria/sdcpp_pin.py judges. Writes JSON via --out only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

ZI_REPO = "unsloth/Z-Image-Turbo-GGUF"
ZI_GGUF = "z-image-turbo-Q2_K.gguf"
ZI_PROMPT = "a red fox sitting in fresh snow at sunrise, soft golden light, detailed fur, photograph"
H3_REPO = "unsloth/MiniMax-H3-GGUF"
H3_FILES = {"dit_v": "minimax_h3_fl2va_pruned-Q2_K.gguf", "te": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
            "vae_v": "vae/minimax_h3_video_vae_fp16.safetensors", "avae": "vae/minimax_h3_audio_vae_fp32.safetensors"}
H3_PROMPT = "a red fox walking through fresh snow at sunrise, soft golden light, detailed fur, cinematic"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
RETRY = re.compile(r"retrying device allocation with (\d+) tokens per tile")
TIMES = {
    "load_s": re.compile(r"loading tensors completed, taking ([0-9.]+) ?(m?s)"),
    "te_s": re.compile(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"),
    "sampling_s": re.compile(r"(?<!\(high noise\) )sampling completed, taking ([0-9.]+) ?(m?s)"),
    "vae_s": re.compile(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"),
    "gen_s": re.compile(r"generate_(?:video|image) completed in ([0-9.]+) ?(m?s)"),
}
EXE = ".exe" if sys.platform == "win32" else ""


def clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS
           and not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return env


def parse_log(text: str) -> dict:
    out: dict = {}
    for k, rx in TIMES.items():
        hits = rx.findall(text)
        if hits:
            out[k] = round(sum(float(v) / (1000.0 if u == "ms" else 1.0) for v, u in hits), 3)
    out["tile_retries"] = [int(x) for x in RETRY.findall(text)]
    lines = text.splitlines()
    out["tile_lines"] = [x[-240:] for x in lines if re.search(r"tokens per tile|token til|does not fit", x, re.I)][:12]
    out["device_lines"] = [x[-200:] for x in lines if re.search(r"ggml_vulkan|Vulkan0|ROCm0|ggml_cuda_init|"
                                                                r"model buffer size|using device", x)][:10]
    out["buffer_lines"] = [x[-200:] for x in lines if "compute buffer size" in x][-8:]
    bad = [x for x in lines if re.search(r"\[(E|ERROR)\]|error:|GGML_ASSERT|abort|out of memory|failed to alloc"
                                         r"|ErrorOutOfDeviceMemory|exception", x, re.I)]
    out["error_lines"] = [b[-300:] for b in bad[-10:]]
    out["log_tail"] = [x[-300:] for x in lines[-25:]]
    return out


def run_cli(cmd: list, log: Path, timeout_s: int, env: dict) -> dict:
    t0 = time.time()
    timed_out = False
    with open(log, "w", encoding = "utf-8", errors = "replace") as fh:
        p = subprocess.Popen(cmd, stdout = fh, stderr = subprocess.STDOUT, stdin = subprocess.DEVNULL, env = env)
        try:
            rc = p.wait(timeout = timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            p.kill()  # this exact child only
            rc = p.wait()
    r = {"rc": rc, "timed_out": timed_out, "wall_s": round(time.time() - t0, 2), "cmd": " ".join(map(str, cmd))[-1500:]}
    r.update(parse_log(log.read_text(encoding = "utf-8", errors = "replace")))
    return r


def avi_frames(p: Path) -> bytes:
    d = p.read_bytes()
    frames = []

    def walk(off: int, end: int) -> None:
        while off + 8 <= end:
            cid = d[off:off + 4]
            size = struct.unpack("<I", d[off + 4:off + 8])[0]
            if cid in (b"RIFF", b"LIST"):
                walk(off + 12, min(off + 8 + size, end))
            elif cid in (b"00db", b"00dc"):
                frames.append(d[off + 8:off + 8 + size])
            off += 8 + size + (size & 1)

    walk(0, len(d))
    return b"".join(frames)


def compare(ref: bytes, x: bytes) -> dict:
    if len(ref) != len(x):
        return {"psnr": None, "len_mismatch": [len(ref), len(x)], "identical": False}
    if ref == x:
        return {"psnr": "inf", "max_abs": 0, "mean_abs": 0.0, "identical": True}
    import numpy as np

    a = np.frombuffer(ref, dtype = np.uint8).astype(np.int16)
    b = np.frombuffer(x, dtype = np.uint8).astype(np.int16)
    diff = a - b
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    return {"psnr": round(10 * math.log10(255 * 255 / mse), 2), "max_abs": int(np.abs(diff).max()),
            "mean_abs": round(float(np.mean(np.abs(diff))), 5), "frac_diff": round(float(np.mean(diff != 0)), 5),
            "identical": False}


def png_pixels(path: Path) -> dict:
    from PIL import Image
    import numpy as np

    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype = np.float32)
    return {"px_sha": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": list(im.size),
            "mean": round(float(arr.mean()), 3), "std": round(float(arr.std()), 3)}


def worker(checkout: Path, out: Path, art: Path, a) -> None:
    rec: dict = {"platform": sys.platform, "cells_done": []}
    art.mkdir(parents = True, exist_ok = True)
    env = clean_env()

    def save():
        out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    def cell(name, fn):
        t0 = time.time()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            rec[f"{name}_error"] = f"{type(exc).__name__}: {exc}"
            rec[f"{name}_traceback"] = traceback.format_exc()[-3000:]
        rec[f"{name}_cell_s"] = round(time.time() - t0, 1)
        rec["cells_done"].append(name)
        save()

    backend_dir = checkout / "studio" / "backend"
    installer = checkout / "studio" / "install_sd_cpp_prebuilt.py"
    sys.path.insert(0, str(backend_dir))
    os.chdir(backend_dir)
    import logging

    logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
    import torch

    rec["torch"] = torch.__version__
    rec["hip"] = getattr(torch.version, "hip", None)
    rec["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    import importlib.util

    spec = importlib.util.spec_from_file_location("_sdinst", installer)
    inst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inst)
    rec["pinned_tag"] = inst.DEFAULT_TAG
    rec["pinned_repo"] = inst.DEFAULT_REPO
    save()
    zi_files: dict = {}
    from huggingface_hub import hf_hub_download

    # ---- zi_studio: Z-Image through Studio's own image route --------------------------------------------------
    def zi_studio():
        from core.inference import diffusion_engine_router as R
        from core.inference import sd_cpp_backend as S
        from core.inference.diffusion_device import resolve_diffusion_device_target
        from core.inference.diffusion_families import detect_family, sd_cpp_text_encoders_for

        d: dict = {}
        rec["zi_studio"] = d
        fam = detect_family(ZI_REPO)
        d["family"] = getattr(fam, "name", None)
        backend = resolve_diffusion_device_target().backend
        d["torch_backend"] = backend
        d["image_install_accelerator"] = R.image_install_accelerator(backend)
        if hasattr(R, "image_build_accelerator"):
            d["image_build_accelerator"] = R.image_build_accelerator(backend, None, fam)
        files = [(ZI_REPO, ZI_GGUF, "--diffusion-model")] + list(sd_cpp_text_encoders_for(fam, ZI_REPO, ZI_GGUF))
        if getattr(fam, "sd_cpp_vae", None):
            files.append((*tuple(fam.sd_cpp_vae)[:2], "--vae"))
        d["files"] = [f"{r}/{f} {fl}" for r, f, fl in files]
        try:
            from core.inference.diffusion_families import mirror_repo
        except Exception:  # noqa: BLE001
            mirror_repo = lambda r: None  # noqa: E731
        t0 = time.perf_counter()
        for r, f, fl in files:
            fl = fl if fl.startswith("-") else f"--{fl}"
            zi_files[fl] = hf_hub_download(mirror_repo(r) or r, f, token = False)
        d["download_s"] = round(time.perf_counter() - t0, 2)
        save()
        t0 = time.perf_counter()
        engine = R.select_and_activate_engine(fam, model_kind = "gguf", gguf_filename = ZI_GGUF,
                                             engine = a.zi_engine or None)
        d["engine_pick"] = a.zi_engine
        d["select_s"] = round(time.perf_counter() - t0, 2)
        d["active_engine"] = R.active_engine_name()
        binary = S.find_sd_server_binary() or S.find_sd_cpp_binary()
        d["binary"] = binary
        d["installed_accelerator"] = S._installed_accelerator_of(binary) if binary else None
        root = S.owning_managed_root(binary) if binary else None
        if root is not None:
            d["install_record"] = {k: v for k, v in S._installer_module().read_install_record(root).items()
                                   if k in ("accelerator", "repo", "tag", "requested_tag", "asset")}
        save()
        if d["active_engine"] != "sd_cpp":
            raise RuntimeError(f"engine {d['active_engine']} is not sd_cpp")
        t0 = time.perf_counter()
        engine.begin_load(ZI_REPO, gguf_filename = ZI_GGUF, model_kind = "gguf", local_files_only = False)
        deadline = time.time() + 2400
        while True:
            p = engine.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        d["load_s"] = round(time.perf_counter() - t0, 2)
        st = engine.status() or {}
        d["status"] = {k: st.get(k) for k in ("family", "device", "sd_accelerator", "accelerator", "offload_policy")}
        run_bin = getattr(getattr(getattr(engine, "_state", None), "server", None), "binary", None)
        d["running_binary"] = run_bin
        d["running_accelerator"] = S._installed_accelerator_of(run_bin) if run_bin else None
        save()
        t0 = time.perf_counter()
        res = engine.generate(prompt = ZI_PROMPT, width = a.zi_size, height = a.zi_size, steps = a.zi_steps,
                              seed = 42)
        d["render_s"] = round(time.perf_counter() - t0, 2)
        images = res.get("images") or []
        d["n_images"] = len(images)
        if images:
            import base64
            import io

            from PIL import Image

            img = images[0]
            if isinstance(img, (bytes, bytearray)):
                img = Image.open(io.BytesIO(img))
            elif isinstance(img, str):
                img = Image.open(io.BytesIO(base64.b64decode(img.split(",", 1)[-1])))
            png = art / "zi_studio.png"
            img.convert("RGB").save(png)
            d["image"] = png_pixels(png)
        try:
            engine.unload()
        except Exception as exc:  # noqa: BLE001
            d["unload_error"] = repr(exc)

    cell("zi_studio", zi_studio)

    # ---- installer: print-asset + the pinned Vulkan bundle -----------------------------------------------------
    vk: dict = {}

    def installer_cell():
        d: dict = {}
        rec["installer"] = d
        for name, extra in (("auto", []), ("rocm", ["--accelerator", "rocm"]), ("vulkan", ["--accelerator", "vulkan"])):
            p = subprocess.run([sys.executable, "-I", str(installer), "--print-asset", *extra], capture_output = True,
                               text = True, errors = "replace", env = env, timeout = 600)
            d[f"print_asset_{name}"] = {"rc": p.returncode, "out": (p.stdout + p.stderr).strip().splitlines()[-3:]}
        dest = Path(env["UNSLOTH_STUDIO_HOME"]) / "sd_vulkan"
        t0 = time.time()
        p = subprocess.run([sys.executable, "-I", str(installer), "--accelerator", "vulkan", "--install-dir", str(dest)],
                           capture_output = True, text = True, errors = "replace", env = env, timeout = 1800)
        d["install_rc"] = p.returncode
        d["install_s"] = round(time.time() - t0, 1)
        d["install_tail"] = (p.stdout + p.stderr).strip().splitlines()[-8:]
        recf = dest / ".unsloth-sd-cpp-install.json"
        d["install_record"] = json.loads(recf.read_text(encoding = "utf-8")) if recf.is_file() else None
        clis = sorted(x for x in dest.rglob(f"sd-cli{EXE}") if x.is_file())
        d["cli"] = str(clis[0]) if clis else None
        if clis:
            vk["cli"] = str(clis[0])
            vk["env"] = dict(env, PATH = str(clis[0].parent) + os.pathsep + env.get("PATH", ""))
            v = subprocess.run([str(clis[0]), "--version"], capture_output = True, text = True, errors = "replace",
                               env = vk["env"], timeout = 120)
            d["version"] = (v.stdout + v.stderr).strip()[-300:]

    cell("installer", installer_cell)

    # ---- zi_vk: Z-Image on the pinned Vulkan sd-cli, twice ----------------------------------------------------
    def zi_vk():
        if not vk.get("cli"):
            raise RuntimeError("no Vulkan sd-cli installed")
        if not zi_files:
            raise RuntimeError("no Z-Image files from the studio cell")
        runs = []
        rec["zi_vk"] = runs
        for i in range(2):
            outp = art / f"zi_vk_{i}.png"
            cmd = [vk["cli"]]
            for fl, path in zi_files.items():
                cmd += [fl, path]
            cmd += ["--cfg-scale", "1", "-p", ZI_PROMPT, "-W", str(a.zi_size), "-H", str(a.zi_size), "--steps",
                    str(a.zi_steps), "--seed", "42", "--rng", "cpu", "--diffusion-fa", "-v", "-o", str(outp)]
            r = run_cli(cmd, art / f"zi_vk_{i}.log", 1800, vk["env"])
            if r["rc"] == 0 and outp.is_file():
                r["image"] = png_pixels(outp)
            runs.append(r)
            save()

    cell("zi_vk", zi_vk)

    # ---- h3: MiniMax-H3 video on the pinned Vulkan sd-cli, capped then uncapped -------------------------------
    def h3():
        d: dict = {}
        rec["h3"] = d
        try:
            from core.inference import diffusion_engine_router as R
            from core.inference import sd_cpp_backend as S
            from core.inference.diffusion_device import resolve_diffusion_device_target

            torch_acc = R._install_accelerator_for(resolve_diffusion_device_target().backend)
            d["studio_torch_accelerator"] = torch_acc
            d["studio_h3_video_accelerator"] = S.h3_install_accelerator(torch_acc)
        except Exception as exc:  # noqa: BLE001
            d["studio_route_error"] = f"{type(exc).__name__}: {exc}"
        if not vk.get("cli"):
            raise RuntimeError("no Vulkan sd-cli installed")
        f = {}
        t0 = time.perf_counter()
        for k, name in H3_FILES.items():
            f[k] = hf_hub_download(H3_REPO, name, token = False)
        d["download_s"] = round(time.perf_counter() - t0, 2)
        save()
        w, h = (int(x) for x in a.h3_size.split("x"))
        frames_ref = {}
        for tag, cap in (("capped", str(a.h3_cap)), ("uncapped", "-1")):
            outp = art / f"h3_{tag}.avi"
            cmd = [vk["cli"], "-M", "vid_gen", "--diffusion-model", f["dit_v"], "--vae", f["vae_v"], "--audio-vae",
                   f["avae"], "--llm", f["te"], "--cfg-scale", "1", "--fps", "24", "--video-frames", str(a.h3_frames),
                   "--sampling-method", "res_multistep", "--scheduler", "simple", "--flow-shift", "12",
                   "--audio-flow-shift", "3", "-p", H3_PROMPT, "-W", str(w), "-H", str(h), "--steps",
                   str(a.h3_steps), "--seed", "42", "--rng", "cpu", "--flash-attn", "off,diffusion=on,te=auto",
                   "--offload-to-cpu", "--clip-on-cpu", "--max-vram", cap, "-v", "-o", str(outp), "--lossless-video"]
            r = run_cli(cmd, art / f"h3_{tag}.log", a.h3_timeout, vk["env"])
            r["max_vram"] = cap
            if r["rc"] == 0 and outp.is_file():
                px = avi_frames(outp)
                frames_ref[tag] = px
                r["frames_sha"] = hashlib.sha256(px).hexdigest()[:16]
                r["frames_bytes"] = len(px)
                try:
                    outp.unlink()  # big; the hash + PSNR are the record
                except OSError:
                    pass
            d[tag] = r
            save()
        if "capped" in frames_ref and "uncapped" in frames_ref:
            d["capped_vs_uncapped"] = compare(frames_ref["uncapped"], frames_ref["capped"])
            try:
                import numpy as np

                arr = np.frombuffer(frames_ref["capped"], dtype = np.uint8)
                d["capped_std"] = round(float(arr.std()), 3)
            except Exception:  # noqa: BLE001
                pass

    if not a.skip_h3:
        cell("h3", h3)
    else:
        rec["h3_skipped"] = True
    save()


def host_rocm_dirs() -> dict:
    names = ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5")
    found: dict = {}
    for root, _dirs, files in os.walk(sys.prefix):
        for name in names:
            if name in files and name not in found:
                found[name] = root
        if len(found) == len(names):
            break
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--worker", action = "store_true")
    ap.add_argument("--zi-size", type = int, default = 512)
    ap.add_argument("--zi-steps", type = int, default = 4)
    ap.add_argument("--h3-size", default = "832x480")
    ap.add_argument("--h3-frames", type = int, default = 49)
    ap.add_argument("--h3-steps", type = int, default = 2)
    ap.add_argument("--h3-cap", default = "1.23")
    ap.add_argument("--h3-timeout", type = int, default = 3600)
    ap.add_argument("--skip-h3", action = "store_true")
    ap.add_argument("--zi-engine", default = "")
    ap.add_argument("--timeout", type = int, default = 10800)
    a = ap.parse_args()
    checkout = Path(a.checkout).resolve()
    out = Path(a.out).resolve()
    art = out.parent / f"pin_{a.state}"
    if a.worker:
        worker(checkout, out, art, a)
        return 0
    tmp = Path(os.environ.get("RUNNER_TEMP") or out.parent)
    env = clean_env()
    env["UNSLOTH_STUDIO_HOME"] = str(tmp / f"pin_home_{a.state}")
    env.setdefault("HF_HOME", str(tmp / "pin_hf_home"))  # shared by both states: one download per job
    env["PYTHONUNBUFFERED"] = "1"
    env["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
    for k in ("UNSLOTH_SD_CPP_TAG", "UNSLOTH_SD_CPP_REPO", "SD_CLI_PATH", "UNSLOTH_SD_CPP_PATH"):
        env.pop(k, None)
    Path(env["UNSLOTH_STUDIO_HOME"]).mkdir(parents = True, exist_ok = True)
    host_rocm = None
    if sys.platform.startswith("linux"):
        found = host_rocm_dirs()
        dirs = list(dict.fromkeys(found.values()))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        host_rocm = {"sonames": found}
    wout = out.parent / f"pin_worker_{a.state}.json"
    log = out.parent / f"pin_worker_{a.state}.log"
    rec: dict = {"state": a.state, "studio_home": env["UNSLOTH_STUDIO_HOME"], "hf_home": env["HF_HOME"],
                 "host_rocm": host_rocm}
    argv = [sys.executable, "-u", __file__, "--worker", "--state", a.state, "--checkout", str(checkout), "--out",
            str(wout), "--zi-size", str(a.zi_size), "--zi-steps", str(a.zi_steps), "--h3-size", a.h3_size,
            "--h3-frames", str(a.h3_frames), "--h3-steps", str(a.h3_steps), "--h3-cap", str(a.h3_cap),
            "--h3-timeout", str(a.h3_timeout)] + (["--skip-h3"] if a.skip_h3 else []) + ["--zi-engine", a.zi_engine]
    t0 = time.time()
    with open(log, "w", encoding = "utf-8") as fh:
        p = subprocess.Popen(argv, stdout = fh, stderr = subprocess.STDOUT, env = env)
        try:
            rec["worker_rc"] = p.wait(timeout = a.timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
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
        rec["log_sdcpp"] = [x[:400] for x in lines if re.search(r"sd_cpp|falling back|stable-diffusion\.cpp|asset", x)][:30]
        rec["log_tail"] = [x[:400] for x in lines[-30:]]
    except OSError:
        pass
    out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
