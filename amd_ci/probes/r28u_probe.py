#!/usr/bin/env python3
"""MiniMax-H3 video DiT on the published Vulkan engine: seconds per step of two GGUF files, then the matmul alone per weight type. Head state only."""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "r28u"))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out")
p.add_argument("--cells", default = "UD-Q3_K_XL,Q4_K,UD-Q3_K_XL,Q4_K"); p.add_argument("--size", default = "864x480x124"); p.add_argument("--steps", type = int, default = 3); p.add_argument("--vram", default = "14"); p.add_argument("--budget", type = float, default = 23)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "args": vars(a), "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); GIB = 2**30
W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r28u_work"; W.mkdir(parents = True, exist_ok = True); LOGS = out.parent / "r28u_logs"; LOGS.mkdir(parents = True, exist_ok = True)
TAG = "master-982-0518b34-u9a9d80d"; ZIP = f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"; REL = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/"
FILES = {**{q: f"minimax_h3_fl2va_pruned-{q}.gguf" for q in dict.fromkeys(a.cells.split(","))}, "te": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf", "vae": "vae/official/minimax_h3_video_vae_fp16.safetensors", "avae": "vae/official/minimax_h3_audio_vae_fp32.safetensors"}
PROMPT = "A wooden sailing boat crosses a calm bay in the evening sun, slow camera move, sound of small waves"
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; ENV.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
def table(path):
    try: return {l.split()[0].rstrip(":"): int(l.split()[1]) for l in open(path)}
    except (OSError, ValueError, IndexError): return {}
def num(path):
    try: return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError): return None
def card(): return {n: max([num(f) or 0 for f in glob.glob(f"/sys/class/drm/card*/device/mem_info_{n}")] or [0]) for n in ("vram_used", "gtt_used", "vram_total", "gtt_total")}
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as g:
        while (b := g.read(8 << 20)): h.update(b)
    return h.hexdigest()
def ranges(url, dst, size, part = 64 << 20, lanes = 24):
    """The file in 64 MiB pieces over many connections; a server that ignores Range (200) is refused, the caller then takes one stream."""
    todo, lock, bad = list(range(0, size, part))[::-1], threading.Lock(), []; fd = os.open(dst, os.O_CREAT | os.O_RDWR); os.ftruncate(fd, size)
    def lane():
        while not bad:
            with lock:
                if not todo: return
                at = todo.pop()
            end = min(at + part, size)
            for i in range(6):
                try:
                    pos = at
                    with urllib.request.urlopen(urllib.request.Request(url, headers = {"Range": f"bytes={at}-{end - 1}", "User-Agent": "hubpin", "Accept-Encoding": "identity"}), timeout = 60) as r:
                        if r.status != 206: bad.append(f"status {r.status} for a range"); return
                        while (b := r.read(1 << 20)): os.pwrite(fd, b, pos); pos += len(b)
                    if pos == end: break
                    raise OSError(f"short piece {pos - at}")
                except Exception as x:
                    if i == 5: bad.append(repr(x)[:200])
                    time.sleep(2 * i)
    t = [threading.Thread(target = lane, daemon = True) for _ in range(lanes)]; [x.start() for x in t]; [x.join() for x in t]; os.close(fd)
    if bad: raise OSError(bad[0])
def fetch(base, repo, name):
    d = W / "models" / Path(name).name; d.parent.mkdir(exist_ok = True); url = f"{base}/{repo}/resolve/main/{name}"; t = time.time()
    info = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{repo}/paths-info/main", data = json.dumps({"paths": [name]}).encode(), headers = {"Content-Type": "application/json", "User-Agent": "hubpin"}), timeout = 60))[0]; want = info["lfs"]["oid"]
    if not d.exists():
        try: ranges(url, f"{d}.part", info["size"])
        except Exception as x:
            say(f"{name}: pieces failed ({x!r}), one stream"); Path(f"{d}.part").unlink(missing_ok = True); rc = subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", f"{d}.part", url], env = ENV, timeout = 2400).returncode
            if rc: raise RuntimeError(f"curl rc {rc} for {name}")
        os.replace(f"{d}.part", d)
    t1 = time.time()
    if sha(d) != want: raise RuntimeError(f"sha256 of {name} is wrong")
    say(f"{name} {d.stat().st_size / GIB:.2f} GiB, fetched in {t1 - t:.0f} s, sha256 right"); return d
def busy(): return max([num(f) or 0 for f in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")] or [-1])
def cell(name, dit, m, exe, size, steps):
    """One clip up to the end of its last step, then the engine is ended: the decode is not measured."""
    w, h, f = size.split("x"); idle = []
    for _ in range(8): idle.append(busy()); time.sleep(0.25)
    cmd = [exe, "--mode", "vid_gen", "--diffusion-model", m[dit], "--vae", m["vae"], "--audio-vae", m["avae"], "--llm", m["te"], "--prompt", PROMPT, "--cfg-scale", "1.0", "--width", w, "--height", h, "--video-frames", f, "--fps", "24", "--steps", steps, "--sampling-method", "res_multistep", "--scheduler", "simple", "--seed", "42", "--rng", "cpu", "--output", W / f"{name}.avi", "--offload-to-cpu", "--flash-attn", "off,diffusion=on,te=auto", "--max-vram", a.vram, "-v"]
    r = {"cell": name, "dit": dit, "busy_before": idle}; e = dict(ENV); e["LD_LIBRARY_PATH"] = str(Path(exe).parent); log = open(LOGS / f"{name}.log", "wb"); c0 = card(); peak = 0; t0 = time.time(); left = a.budget * 60 - (t0 - T0)
    q = subprocess.Popen([*map(str, cmd)], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, env = e, cwd = str(Path(exe).parent)); stop = threading.Timer(max(5, left), q.kill); stop.start(); seen, ev, txt = 0, [], b""
    while (b := os.read(q.stdout.fileno(), 65536)):
        now = time.time() - t0; log.write(b); txt += b; c = card(); peak = max(peak, c["vram_used"] + c["gtt_used"] - c0["vram_used"] - c0["gtt_used"])
        for n in re.findall(rb"(\d+)/(\d+) - ", txt[-4000:]):
            if int(n[1]) == steps and int(n[0]) > seen: seen = int(n[0]); ev.append(round(now, 2))
        if seen >= steps or b"sampling completed" in txt: r["ended_after_last_step"] = True; q.kill(); break
    q.wait(); stop.cancel(); log.close(); s = txt.decode("utf-8", "replace").replace("\r", "\n")
    r.update(steps_seen = seen, step_end_s = ev, step_s = [round(y - x, 2) for x, y in zip(ev, ev[1:])], card_and_shared_gib = round(peak / GIB, 2), types = [x.strip()[-200:] for x in s.splitlines() if "Diffusion model weight type stat" in x], lines = [x.strip()[-220:] for x in s.splitlines() if re.search(r"ggml_vulkan: 0|version:|compute buffer|segments|get_learned_condition completed|sampling completed|flash attention|\[E|out of memory|upcoming", x)][:25], tail = None if seen >= steps else s[-1200:])
    R["cells"].append(r); save(); say(json.dumps({k: v for k, v in r.items() if k not in ("lines", "tail")})); return r
try:
    try: import torch; R["torch"] = torch.__version__
    except Exception as x: R["torch"] = repr(x)[:80]
    R["host"] = {**{k: round(v / 2**20, 1) for k, v in table("/proc/meminfo").items() if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")}, "card_gib": {k: round(v / GIB, 2) for k, v in card().items()}, "kernel": os.uname().release, "swappiness": num("/proc/sys/vm/swappiness"), "disk": subprocess.run(["df", "-hT", str(W)], capture_output = True, text = True).stdout.splitlines()[-1:]}; save(); say(json.dumps(R["host"]))
    d = W / "engine"
    if not d.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(W / ZIP), REL + ZIP], check = True, env = ENV); zipfile.ZipFile(W / ZIP).extractall(d)
    exe = next(x for x in d.rglob("sd-cli") if x.is_file()); exe.chmod(0o755); R["engine"] = {"tag": TAG, "zip_sha256": sha(W / ZIP), "devices": subprocess.run([str(exe), "--list-devices"], capture_output = True, text = True, env = {**ENV, "LD_LIBRARY_PATH": str(exe.parent)}).stdout[-600:]}; save(); say(R["engine"]["devices"].strip())
    import hubpin; base = hubpin.start(); m = {k: fetch(base, "unsloth/MiniMax-H3-GGUF", v) for k, v in FILES.items()}; R["weights_gib"] = {k: round(v.stat().st_size / GIB, 2) for k, v in m.items()}; R["fetch_s"] = round(time.time() - T0); save()
    for i, c in enumerate(a.cells.split(",")): cell(f"{i}_{c}", c, m, exe, a.size, a.steps)
    left = a.budget * 60 - (time.time() - T0)
    if left > 25:
        q = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "r28u" / "mm.py"), str(exe.parent / "libggml-vulkan.so"), str(exe.parent), str(LOGS / "mm.json")], env = {**ENV, "LD_LIBRARY_PATH": str(exe.parent), "MM_SECONDS": str(min(100, left - 15))}, capture_output = True, text = True, timeout = left); R["mm_rc"], R["mm_tail"] = q.returncode, (q.stdout + q.stderr)[-1200:]
        if (LOGS / "mm.json").exists(): R["mm"] = json.loads((LOGS / "mm.json").read_text())
    else: R["mm_rc"] = "left out for time"
    R["done"] = True
except Exception as x: import traceback; R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
save(); shutil.rmtree(W, ignore_errors = True)
