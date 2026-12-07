#!/usr/bin/env python3
"""Probe: which sd.cpp build Studio's MiniMax-H3 video route installs on a Linux ROCm-torch host, and how that build
renders H3 video uncapped and under a --max-vram cap.

Per state, against that checkout's own studio/backend, in a fresh Studio home (its own managed sd.cpp tree), on the
runner's ROCm torch, with no token. Cells run in order, each in its own try, the JSON saved after every one:
  route    torch accelerator, h3_mirror_vulkan_preferred / h3_install_accelerator / preferred_accelerator.
  install  ensure_h3_sd_cpp_binary(accelerator = what the route asked): binary, install record (repo / tag / asset /
           accelerator), sd-cli --version, which H3 flags its --help lists.
  h3       MiniMax-H3 video (fl2va Q2_K, SIZE x FRAMES, STEPS steps, seed 42) on that sd-cli: uncapped twice
           (--max-vram -1; A/A spread + timing), then capped once (--max-vram CAP, text encoder on CPU so the cap
           binds the denoiser). Per run: rc, wall, load / te / sampling / vae seconds, tiling retries, error lines,
           peak amdgpu VRAM / GTT above the pre-launch reading, frame hash. Raw frames are kept under RUNNER_TEMP so
           the second state can compute PSNR against the first (cross-state, uncapped and capped).

Observes only; criteria/h3v_linux_vk.py judges. Writes JSON via --out only.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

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
                                                                r"model buffer size|using device|segment", x)][:14]
    out["buffer_lines"] = [x[-200:] for x in lines if "compute buffer size" in x][-8:]
    out["step_lines"] = [x[-160:] for x in lines if re.search(r"\d+/\d+ - [0-9.]+s/it|[0-9.]+it/s", x)][-6:]
    bad = [x for x in lines if re.search(r"\[(E|ERROR)\]|error:|GGML_ASSERT|abort|out of memory|failed to alloc"
                                         r"|ErrorOutOfDeviceMemory|exception|unknown argument|invalid argument", x, re.I)]
    out["error_lines"] = [b[-300:] for b in bad[-10:]]
    out["log_tail"] = [x[-300:] for x in lines[-25:]]
    return out


def amdgpu_mem_files() -> list:
    out = []
    for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
        try:
            if Path(dev, "vendor").read_text().strip() != "0x1002":
                continue
        except OSError:
            continue
        v, g = Path(dev, "mem_info_vram_used"), Path(dev, "mem_info_gtt_used")
        if v.is_file() and g.is_file() and (dev, v, g) not in out:
            out.append((dev, v, g))
    return out


def read_mem(files) -> tuple:
    vram = gtt = 0
    for _d, v, g in files:
        try:
            vram += int(v.read_text().strip())
            gtt += int(g.read_text().strip())
        except (OSError, ValueError):
            pass
    return vram, gtt


def run_cli(cmd: list, log: Path, timeout_s: int, env: dict) -> dict:
    files = amdgpu_mem_files()
    base = read_mem(files)
    peak = list(base)
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            v, g = read_mem(files)
            peak[0] = max(peak[0], v)
            peak[1] = max(peak[1], g)
            stop.wait(0.25)

    th = threading.Thread(target = sample, daemon = True)
    th.start()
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
    wall = round(time.time() - t0, 2)
    stop.set()
    th.join(5)
    mib = 1024 * 1024
    r = {"rc": rc, "timed_out": timed_out, "wall_s": wall, "cmd": " ".join(map(str, cmd))[-1500:],
         "mem_cards": [d for d, _v, _g in files], "vram_before_mib": round(base[0] / mib),
         "gtt_before_mib": round(base[1] / mib), "vram_peak_delta_mib": round((peak[0] - base[0]) / mib),
         "gtt_peak_delta_mib": round((peak[1] - base[1]) / mib),
         "dev_peak_delta_mib": round((peak[0] - base[0] + peak[1] - base[1]) / mib)}
    r.update(parse_log(log.read_text(encoding = "utf-8", errors = "replace")))
    return r


def avi_frames(p: Path) -> list:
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
    return frames


def decode_frames(raw: list, w: int, h: int) -> list:
    """Each AVI frame as top-down RGB bytes: MJPEG chunks decoded, uncompressed DIB (bottom-up BGR) flipped."""
    import io

    import numpy as np
    from PIL import Image

    out = []
    for f in raw:
        if f[:2] == b"\xff\xd8":
            out.append(np.asarray(Image.open(io.BytesIO(f)).convert("RGB"), dtype = np.uint8).tobytes())
        elif len(f) >= w * h * 3:
            stride = len(f) // h
            arr = np.frombuffer(f, dtype = np.uint8).reshape(h, stride)[:, :w * 3].reshape(h, w, 3)
            out.append(np.ascontiguousarray(arr[::-1, :, ::-1]).tobytes())
        else:
            out.append(f)
    return out


def compare(ref: list, x: list) -> dict:
    if len(ref) != len(x) or any(len(a) != len(b) for a, b in zip(ref, x)):
        return {"psnr": None, "len_mismatch": [len(ref), len(x)], "identical": False}
    if ref == x:
        return {"psnr": "inf", "min_frame_psnr": "inf", "max_abs": 0, "identical": True}
    import numpy as np

    a = np.frombuffer(b"".join(ref), dtype = np.uint8).astype(np.int16)
    b = np.frombuffer(b"".join(x), dtype = np.uint8).astype(np.int16)
    diff = a - b
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    per = []
    for fa, fb in zip(ref, x):
        d2 = np.frombuffer(fa, dtype = np.uint8).astype(np.float64) - np.frombuffer(fb, dtype = np.uint8)
        m = float(np.mean(d2 ** 2))
        per.append(99.0 if m == 0 else 10 * math.log10(255 * 255 / m))
    return {"psnr": round(10 * math.log10(255 * 255 / mse), 2), "min_frame_psnr": round(min(per), 2),
            "max_abs": int(np.abs(diff).max()), "mean_abs": round(float(np.mean(np.abs(diff))), 4),
            "frac_diff": round(float(np.mean(diff != 0)), 5), "identical": False}


def save_frames(frames: list, path: Path) -> None:
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", len(frames)))
        for f in frames:
            fh.write(struct.pack("<I", len(f)))
            fh.write(f)


def load_frames(path: Path) -> list:
    d = path.read_bytes()
    n = struct.unpack("<I", d[:4])[0]
    off, out = 4, []
    for _ in range(n):
        size = struct.unpack("<I", d[off:off + 4])[0]
        out.append(d[off + 4:off + 4 + size])
        off += 4 + size
    return out


def sample_pngs(frames: list, w: int, h: int, prefix: Path) -> list:
    saved = []
    try:
        import numpy as np
        from PIL import Image

        for i in sorted({0, len(frames) // 2, len(frames) - 1}):
            f = frames[i]
            if len(f) != w * h * 3:
                continue
            img = Image.fromarray(np.frombuffer(f, dtype = np.uint8).reshape(h, w, 3))
            p = prefix.with_name(f"{prefix.name}_f{i:02d}.png")
            img.save(p)
            saved.append(p.name)
    except Exception as exc:  # noqa: BLE001
        saved.append(f"error: {exc}")
    return saved


def worker(checkout: Path, out: Path, art: Path, a) -> None:
    rec: dict = {"platform": sys.platform, "cells_done": [], "steps": a.steps, "size": a.size, "frames": a.frames,
                 "cap": a.cap}
    art.mkdir(parents = True, exist_ok = True)
    env = clean_env()
    frames_dir = Path(a.frames_dir)
    frames_dir.mkdir(parents = True, exist_ok = True)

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
    save()
    from core.inference import diffusion_engine_router as R
    from core.inference import sd_cpp_backend as S

    sel: dict = {}

    def route():
        from core.inference.diffusion_device import resolve_diffusion_device_target

        d: dict = {}
        rec["route"] = d
        backend = resolve_diffusion_device_target().backend
        d["torch_backend"] = backend
        torch_acc = R._install_accelerator_for(backend)
        d["torch_accelerator"] = torch_acc
        d["h3_mirror_vulkan_preferred"] = S.h3_mirror_vulkan_preferred(torch_acc)
        req = S.h3_install_accelerator(torch_acc)
        d["h3_requested_accelerator"] = req
        d["preferred_accelerator"] = S.preferred_accelerator(req)
        inst = S._installer_module()
        d["pinned_repo"], d["pinned_tag"] = inst.DEFAULT_REPO, inst.DEFAULT_TAG
        sel["acc"] = d["preferred_accelerator"]

    cell("route", route)
    cli: dict = {}

    def install():
        d: dict = {}
        rec["install"] = d
        t0 = time.time()
        binary = S.ensure_h3_sd_cpp_binary(allow_install = True, accelerator = sel.get("acc") or "rocm")
        d["install_s"] = round(time.time() - t0, 1)
        d["binary"] = binary
        if not binary:
            raise RuntimeError("ensure_h3_sd_cpp_binary returned no binary")
        d["installed_accelerator"] = S._installed_accelerator_of(binary)
        root = S.owning_managed_root(binary)
        if root is not None:
            d["install_record"] = {k: v for k, v in S._installer_module().read_install_record(root).items()
                                   if k in ("accelerator", "repo", "tag", "requested_tag", "asset")}
        bdir = Path(binary).parent
        cands = [bdir / "sd-cli", *sorted(Path(root or bdir).rglob("sd-cli"))]
        sd_cli = next((str(c) for c in cands if c.is_file()), None)
        d["sd_cli"] = sd_cli
        if not sd_cli:
            raise RuntimeError(f"no sd-cli next to {binary}")
        cli["path"] = sd_cli
        cli["env"] = dict(env, PATH = str(Path(sd_cli).parent) + os.pathsep + env.get("PATH", ""))
        v = subprocess.run([sd_cli, "--version"], capture_output = True, text = True, errors = "replace",
                           env = cli["env"], timeout = 120)
        d["version"] = (v.stdout + v.stderr).strip()[-300:]
        hp = subprocess.run([sd_cli, "--help"], capture_output = True, text = True, errors = "replace",
                            env = cli["env"], timeout = 120)
        help_text = hp.stdout + hp.stderr
        cli["help"] = help_text
        d["help_flags"] = {f: (f in help_text) for f in ("--max-vram", "--audio-flow-shift", "--lossless-video",
                                                         "--flash-attn", "--diffusion-fa", "--clip-on-cpu",
                                                         "--offload-to-cpu", "--audio-vae")}
        d["help_fa_spec"] = "diffusion=" in help_text

    cell("install", install)

    def h3():
        d: dict = {}
        rec["h3"] = d
        if not cli.get("path"):
            raise RuntimeError("no sd-cli installed")
        from huggingface_hub import hf_hub_download

        f = {}
        t0 = time.perf_counter()
        for k, name in H3_FILES.items():
            f[k] = hf_hub_download(H3_REPO, name, token = False)
        d["download_s"] = round(time.perf_counter() - t0, 2)
        save()
        w, h = (int(x) for x in a.size.split("x"))
        help_text = cli.get("help") or ""
        if "--flash-attn" in help_text and "diffusion=" in help_text:
            fa = ["--flash-attn", "off,diffusion=on,te=auto"]
        elif "--diffusion-fa" in help_text:
            fa = ["--diffusion-fa"]
        else:
            fa = []
        d["fa_flags"] = fa
        # Only flags both builds take, so the two states render the same request: upstream master-982 has neither
        # --audio-flow-shift nor --lossless-video (frames are then MJPEG, decoded before any comparison).
        afs: list = []
        d["audio_flow_shift_sent"] = False
        d["help_has_audio_flow_shift"] = "--audio-flow-shift" in help_text
        d["help_has_lossless_video"] = "--lossless-video" in help_text
        runs = [("uncapped_1", "-1"), ("uncapped_2", "-1"), ("capped", str(a.cap))]
        frames_of: dict = {}
        for tag, cap in runs:
            outp = art / f"h3_{tag}.avi"
            cmd = [cli["path"], "-M", "vid_gen", "--diffusion-model", f["dit_v"], "--vae", f["vae_v"], "--audio-vae",
                   f["avae"], "--llm", f["te"], "--cfg-scale", "1", "--fps", "24", "--video-frames", str(a.frames),
                   "--sampling-method", "res_multistep", "--scheduler", "simple", "--flow-shift", "12", *afs,
                   "-p", H3_PROMPT, "-W", str(w), "-H", str(h), "--steps", str(a.steps), "--seed", "42",
                   "--rng", "cpu", *fa, "--offload-to-cpu", "--clip-on-cpu", "--max-vram", cap, "-v",
                   "-o", str(outp)]
            r = run_cli(cmd, art / f"h3_{tag}.log", a.run_timeout, cli["env"])
            r["max_vram"] = cap
            if r.get("sampling_s"):
                r["s_per_step"] = round(r["sampling_s"] / a.steps, 3)
            if r["rc"] == 0 and outp.is_file():
                raw = avi_frames(outp)
                r["avi_bytes"] = outp.stat().st_size
                r["frame_codec"] = "mjpeg" if raw and raw[0][:2] == b"\xff\xd8" else "raw"
                fr = decode_frames(raw, w, h)
                frames_of[tag] = fr
                r["n_frames"] = len(fr)
                r["frames_sha"] = hashlib.sha256(b"".join(fr)).hexdigest()[:16]
                r["frames_bytes"] = sum(map(len, fr))
                try:
                    import numpy as np

                    r["frames_std"] = round(float(np.frombuffer(b"".join(fr), dtype = np.uint8).std()), 3)
                except Exception:  # noqa: BLE001
                    pass
                if tag != "uncapped_2":
                    r["pngs"] = sample_pngs(fr, w, h, art / f"h3_{tag}")
                    save_frames(fr, frames_dir / f"h3v_{a.state}_{tag}.bin")
                try:
                    outp.unlink()  # big; hashes, PSNR and sample PNGs are the record
                except OSError:
                    pass
            d[tag] = r
            save()
        if "uncapped_1" in frames_of and "uncapped_2" in frames_of:
            d["aa_uncapped"] = compare(frames_of["uncapped_1"], frames_of["uncapped_2"])
        if "uncapped_1" in frames_of and "capped" in frames_of:
            d["capped_vs_uncapped"] = compare(frames_of["uncapped_1"], frames_of["capped"])
        cross: dict = {}
        for other in sorted(frames_dir.glob("h3v_*_uncapped_1.bin")):
            oname = other.name[len("h3v_"):-len("_uncapped_1.bin")]
            if oname == a.state:
                continue
            ref = load_frames(other)
            for tag in ("uncapped_1", "capped"):
                if tag in frames_of:
                    cross[f"{oname}_uncapped_vs_{a.state}_{tag}"] = compare(ref, frames_of[tag])
        d["cross_state"] = cross

    cell("h3", h3)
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
    ap.add_argument("--size", default = "832x480")
    ap.add_argument("--frames", type = int, default = 49)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--cap", default = "1.23")
    ap.add_argument("--run-timeout", type = int, default = 2400)
    ap.add_argument("--frames-dir", default = "")
    ap.add_argument("--timeout", type = int, default = 9000)
    a = ap.parse_args()
    checkout = Path(a.checkout).resolve()
    out = Path(a.out).resolve()
    art = out.parent / f"h3v_{a.state}"
    if a.worker:
        worker(checkout, out, art, a)
        return 0
    tmp = Path(os.environ.get("RUNNER_TEMP") or out.parent)
    env = clean_env()
    env["UNSLOTH_STUDIO_HOME"] = str(tmp / f"h3v_home_{a.state}")
    env.setdefault("HF_HOME", str(tmp / "h3v_hf_home"))  # shared by both states: one download per job
    env["PYTHONUNBUFFERED"] = "1"
    env["UNSLOTH_DISABLE_AUTO_UPDATES"] = "1"
    for k in ("UNSLOTH_SD_CPP_TAG", "UNSLOTH_SD_CPP_REPO", "SD_CLI_PATH", "UNSLOTH_SD_CPP_PATH",
              "UNSLOTH_SD_CPP_H3_MIRROR_VULKAN", "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK",
              "UNSLOTH_SD_CPP_WINDOWS_ROCM"):
        env.pop(k, None)
    Path(env["UNSLOTH_STUDIO_HOME"]).mkdir(parents = True, exist_ok = True)
    frames_dir = tmp / "h3v_frames"
    host_rocm = None
    if sys.platform.startswith("linux"):
        found = host_rocm_dirs()
        dirs = list(dict.fromkeys(found.values()))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        host_rocm = {"sonames": found}
    wout = out.parent / f"h3v_worker_{a.state}.json"
    log = out.parent / f"h3v_worker_{a.state}.log"
    rec: dict = {"state": a.state, "studio_home": env["UNSLOTH_STUDIO_HOME"], "hf_home": env["HF_HOME"],
                 "host_rocm": host_rocm}
    argv = [sys.executable, "-u", __file__, "--worker", "--state", a.state, "--checkout", str(checkout), "--out",
            str(wout), "--size", a.size, "--frames", str(a.frames), "--steps", str(a.steps), "--cap", str(a.cap),
            "--run-timeout", str(a.run_timeout), "--frames-dir", str(frames_dir)]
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
