#!/usr/bin/env python3
"""sd.cpp against sd.cpp on Vulkan, gfx1151 Linux, exclusive GPU.
S = Studio's pinned prebuilt (Vulkan), U = leejet master-1282 Vulkan at its defaults, N = U with SD_VULKAN_DISABLE_CM1_ATTN=1,
R = the ROCm build Studio installs on Linux ROCm hosts for the families that stay on ROCm (leejet master-982), context only.
base state runs S U N R, head state N U S (mirror). Same files, prompt, seed, steps, size, sampler. JSON via --out only."""
import argparse, glob, hashlib, io, json, math, os, re, shutil, struct, subprocess, sys, threading, time, traceback, urllib.request, venv
from pathlib import Path

L, F = "https://github.com/leejet/stable-diffusion.cpp/releases/download/", "https://github.com/unslothai/stable-diffusion.cpp/releases/download/"
ZIPS = {"S": F + "master-982-0518b34-ub8ee94c/sd-master-982-0518b34-ub8ee94c-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip",
        "U": L + "master-1282-96eeca1/sd-master-96eeca1-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
        "R": L + "master-982-0518b34/sd-master-0518b34-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip"}
SSHA = "c283a31b53cbdba7197cd1b15bad6a54363ed1fad591f35a9012d872c1ebf8f0"
H = "unsloth/MiniMax-H3-GGUF"
FILES = {"zimage": {"dit": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "te": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"),
                    "vae": ("unsloth/FLUX.1-schnell", "ae.safetensors")},
         "h3": {"dit": (H, "minimax_h3_fl2va_pruned-Q8_0.gguf"), "te": (H, "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
                "vae": (H, "vae/minimax_h3_video_vae_fp16.safetensors"), "avae": (H, "vae/minimax_h3_audio_vae_fp32.safetensors")}}
PROMPT = "a red fox walking through fresh snow at sunrise, soft golden light, detailed fur, cinematic"
T = {"te_s": r"(?:get_learned_condition completed, taking|encode_prompt completed in) ([0-9.]+) ?(m?s)",
     "sampling_s": r"\] (?:sampling completed, taking|sample completed in) ([0-9.]+) ?(m?s)",
     "vae_s": r"(?:decode_first_stage completed, taking|vae_decode completed in) ([0-9.]+) ?(m?s)",
     "gen_s": r"(?:generate_(?:video|image)|DGL execution) completed in ([0-9.]+) ?(m?s)"}
CLEAN = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}


def unzip(z, d):   # keeps symlinks (zipfile / shutil write them as text files)
    import stat, zipfile
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            if stat.S_ISLNK(i.external_attr >> 16):
                p = Path(d, i.filename); p.parent.mkdir(parents=True, exist_ok=True); p.symlink_to(f.read(i).decode())
            else: f.extract(i, d)


def mem():
    t = [0, 0]
    for d in glob.glob("/sys/class/drm/card*/device"):
        for i, n in enumerate(("mem_info_vram_used", "mem_info_gtt_used")):
            try: t[i] += int(Path(d, n).read_text())
            except (OSError, ValueError): pass
    return t


def run(cmd, log, env, timeout=2700):
    b = mem(); pk = [0]; stop = threading.Event()

    def smp():
        while not stop.is_set():
            pk[0] = max(pk[0], sum(mem()) - sum(b)); stop.wait(.25)
    th = threading.Thread(target=smp, daemon=True); th.start(); t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        try: rc = p.wait(timeout)
        except subprocess.TimeoutExpired: p.kill(); rc = -9; p.wait()
    r = {"rc": rc, "wall_s": round(time.time() - t0, 2)}; stop.set(); th.join(3); r["gpu_peak_mib"] = round(pk[0] / 2**20)
    x = Path(log).read_text(errors="replace")
    for k, rx in T.items():
        v = re.findall(rx, x); r[k] = round(sum(float(q) / (1000 if u == "ms" else 1) for q, u in v), 2) if v else None
    ls = re.split(r"[\r\n]+", x)
    r["dev"] = [y[:260] for y in ls if re.search(r"ggml_vulkan: \d|matrix cores|ROCm0|system_info|CPU backend from", y)][:6]
    r["note"] = [y[:260] for y in ls if re.search(r"flash att|attention|coopmat|conv.direct|cm1|retry", y, re.I)][:14]
    r["steps"] = [y[-60:] for y in ls if re.search(r"\d+/\d+ - +[0-9.]+(s/it|it/s)", y)][-3:]
    if rc: r["tail"] = ls[-18:]
    return r


def avi(p):
    d = Path(p).read_bytes(); out = []

    def walk(o, e):
        while o + 8 <= e:
            c, n = d[o:o + 4], struct.unpack("<I", d[o + 4:o + 8])[0]
            if c in (b"RIFF", b"LIST"): walk(o + 12, min(o + 8 + n, e))
            elif c in (b"00db", b"00dc"): out.append(d[o + 8:o + 8 + n])
            o += 8 + n + (n & 1)
    walk(0, len(d)); return out


def worker(a):
    from huggingface_hub import hf_hub_download
    import numpy as np
    from PIL import Image
    share = Path(a.share); share.mkdir(parents=True, exist_ok=True); art = Path(a.art); art.mkdir(parents=True, exist_ok=True)
    rec = {"runs": [], "cpu": next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if "model name" in x), ""), "cells_done": []}

    def save(): Path(a.out).write_text(json.dumps(rec, indent=1, default=str))
    for c in ("vulkaninfo --summary", "ls /dev/dri /dev/kfd", "free -g", "cat /etc/os-release | head -3"):
        rec[c[:12]] = subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-1800:]
    cli = {}
    for k, u in ZIPS.items():
        d = share / k
        try:
            if not d.exists():
                z = share / f"{k}.zip"; urllib.request.urlretrieve(u, z)
                if k == "S": assert hashlib.sha256(z.read_bytes()).hexdigest() == SSHA
                unzip(z, d); z.unlink()
            c = next(d.rglob("sd-cli")); [q.chmod(0o755) for q in c.parent.iterdir() if q.is_file() and not q.is_symlink()]
            env = dict(CLEAN, LD_LIBRARY_PATH=str(c.parent)); hp = subprocess.run([str(c), "--help"], capture_output=True, text=True, env=env)
            cli[k] = (str(c), env, hp.stdout + hp.stderr); rec[f"help_{k}"] = [hp.returncode, len(cli[k][2]), hp.stderr[-300:]]
        except Exception: rec[f"help_{k}"] = traceback.format_exc()[-900:]
        save()
    cli["N"] = (cli["U"][0], dict(cli["U"][1], SD_VULKAN_DISABLE_CM1_ATTN="1"), cli["U"][2])
    order = "SUNR" if a.state == "base" else "NUS"

    def cell(name, arms, reps):
        t = time.time(); f = {k: hf_hub_download(*v, token=False) for k, v in FILES[name].items()}; rec[f"dl_{name}"] = round(time.time() - t)
        for k in arms:
            if k not in cli: continue
            b, env, hp = cli[k]; up = k in "UN"
            # Studio's argv for S and R; upstream keeps its own defaults (attention auto, direct convolution auto, encoder on the GPU)
            fa = [] if up else (["--flash-attn", "off,diffusion=on,te=auto"] if "--flash-attn" in hp else ["--diffusion-fa"])
            for i in range(reps):
                o = art / f"{name}_{a.state}_{k}{i}.{'png' if name == 'zimage' else 'avi'}"
                if name == "zimage":
                    cmd = [b, "--diffusion-model", f["dit"], "--llm", f["te"], "--vae", f["vae"], "--cfg-scale", "1", "--steps", str(a.zsteps), "-W",
                           str(a.zpx), "-H", str(a.zpx)] + ([] if up else ["--conv-direct", "off,vae=auto"] if "--conv-direct" in hp else [])
                else:
                    w, h = a.size.split("x")
                    cmd = [b, "-M", "vid_gen", "--diffusion-model", f["dit"], "--vae", f["vae"], "--audio-vae", f["avae"], "--llm", f["te"], "--cfg-scale",
                           "1", "--fps", "24", "--video-frames", str(a.frames), "--sampling-method", "res_multistep", "--scheduler", "simple", "--flow-shift",
                           "12", "-W", w, "-H", h, "--steps", str(a.steps), "--offload-to-cpu", "--max-vram", "-1"] + ([] if up else ["--clip-on-cpu"])
                cmd += [*fa, "--rng", "cpu", "--seed", "42", "-p", PROMPT, "-v", "-o", str(o)]
                r = run(cmd, art / f"{name}_{a.state}_{k}{i}.log", env)
                if r["rc"] and up and name == "h3":
                    r2 = run(cmd + ["--clip-on-cpu"], art / f"{name}_{a.state}_{k}{i}b.log", env); r2["first_try"] = r; r = r2
                r.update(cell=name, arm=k, i=i, state=a.state, argv=" ".join(cmd[1:])[-700:])
                n = a.zsteps if name == "zimage" else a.steps
                if r["sampling_s"]: r["s_per_step"] = round(r["sampling_s"] / n, 3)
                try:
                    if o.exists():
                        fr = [o.read_bytes()] if name == "zimage" else avi(o)
                        px = np.stack([np.asarray(Image.open(io.BytesIO(x)).convert("RGB")) for x in fr]); r["sha"] = hashlib.sha256(px.tobytes()).hexdigest()[:16]
                        r["shape"] = list(px.shape); r["std"] = float(px.std()); ref = share / f"ref_{name}.npy"
                        if k == "S" and not ref.exists(): np.save(ref, px)
                        if ref.exists():
                            q = np.load(ref)
                            m = float(np.mean((q.astype(np.float32) - px) ** 2)) if q.shape == px.shape else None
                            r["psnr_vs_S"] = None if m is None else 99.0 if m == 0 else round(10 * math.log10(65025 / m), 2)
                        for j in {0, len(px) // 2, len(px) - 1}: Image.fromarray(px[j]).resize((px.shape[2] // 2, px.shape[1] // 2)).save(art / f"{o.stem}_f{j}.jpg", quality=88)
                        if name != "zimage": o.unlink()
                except Exception: r["img_error"] = traceback.format_exc()[-500:]
                rec["runs"].append(r); save()
    for name, arms, reps in (("zimage", order, 2), ("h3", order, 1)):
        if name not in a.cells.split(","): continue
        try: cell(name, arms, reps)
        except Exception: rec[f"{name}_error"] = traceback.format_exc()[-1500:]
        rec["cells_done"].append(name); save()


def main():
    p = argparse.ArgumentParser()
    for x in ("--state", "--checkout", "--out"): p.add_argument(x, required=True)
    p.add_argument("--worker", action="store_true"); p.add_argument("--cells", default="zimage,h3"); p.add_argument("--zpx", type=int, default=1024)
    p.add_argument("--zsteps", type=int, default=8); p.add_argument("--size", default="864x480"); p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=4); p.add_argument("--share", default=""); p.add_argument("--art", default="")
    p.add_argument("--timeout", type=int, default=9000)
    a, _ = p.parse_known_args()
    a.share = a.share or str(Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "sdvk"); a.art = a.art or str(Path(a.out).resolve().parent / f"sdvk_{a.state}")
    if a.worker: return worker(a)
    a.out = str(Path(a.out).resolve()); v = Path(a.share) / "venv"
    if not (v / "bin/python").exists():
        Path(a.share).mkdir(parents=True, exist_ok=True)
        if shutil.which("uv"): subprocess.run(["uv", "venv", "-q", str(v)], check=True); subprocess.run(["uv", "pip", "install", "-q", "--python", str(v / "bin/python"), "huggingface_hub", "numpy", "pillow"], check=True)
        else: venv.create(v, with_pip=True); subprocess.run([str(v / "bin/python"), "-m", "pip", "install", "-q", "huggingface_hub", "numpy", "pillow"], check=True)
    env = dict(CLEAN, HF_HOME=str(Path(a.share) / "hf"), HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    cmd = [str(v / "bin/python"), str(Path(__file__).resolve()), "--worker", "--share", a.share, "--art", a.art]
    for k in ("state", "checkout", "out", "cells", "zpx", "zsteps", "size", "frames", "steps"): cmd += [f"--{k}", str(getattr(a, k))]
    rc = subprocess.run(cmd, env=env, timeout=a.timeout).returncode
    if not Path(a.out).exists(): Path(a.out).write_text(json.dumps({"error": f"worker rc={rc}"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
