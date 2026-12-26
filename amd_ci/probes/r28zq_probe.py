#!/usr/bin/env python3
"""MiniMax-H3 on the published Vulkan engine: whole clips of one prompt with different weight files, eight frames and the sound of each kept. Head state only."""
import argparse, glob, hashlib, json, os, re, shutil, struct, subprocess, sys, threading, time, urllib.request, zipfile, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "r28zq"))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out")
p.add_argument("--cells", default = "16bit,Q4_K,UD-Q3_K_XL"); p.add_argument("--size", default = "864x480x124"); p.add_argument("--steps", type = int, default = 20); p.add_argument("--vram", default = "14"); p.add_argument("--budget", type = float, default = 195); p.add_argument("--prompt", default = "boat"); p.add_argument("--seed", default = "42")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "args": vars(a), "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); GIB = 2**30
W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r28zq_work"; W.mkdir(parents = True, exist_ok = True); LOGS = out.parent / "r28zq_logs"; LOGS.mkdir(parents = True, exist_ok = True); OUTC = out.parent / "clips"
TAG = "master-982-0518b34-u9a9d80d"; ZIP = f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"; REL = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/"
DIT = {"16bit": ("wangpj/MiniMax-H3_dit_bf16", "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors")}
GG = "unsloth/MiniMax-H3-GGUF"; base_of = lambda c: "16bit" if c.startswith("16bit") else c
FILES = {**{q: DIT.get(q, (GG, f"minimax_h3_fl2va_pruned-{q}.gguf")) for q in dict.fromkeys(base_of(c) for c in a.cells.split(","))}, "te": (GG, "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"), "vae": (GG, "vae/official/minimax_h3_video_vae_fp16.safetensors"), "avae": (GG, "vae/official/minimax_h3_audio_vae_fp32.safetensors")}
TWINS = {"wangpj/MiniMax-H3_dit_bf16": ["cokeadrink/minimax-h3-fl2va-pruned-bf16"]}
PROMPTS = {"boat": "A wooden sailing boat crosses a calm bay in the evening sun, slow camera move, sound of small waves",
 "fox": "A red fox trots through deep snow between birch trees and stops to listen, snowflakes in the air, soft wind and the crunch of snow",
 "market": "A rainy night market street seen from above, umbrellas and paper lanterns, steam from food stalls, a sign that reads OPEN, rain and distant chatter",
 "clock": "An old clockmaker with round glasses looks up from his workbench full of brass gears and says: every clock has its own voice. Ticking clocks in the background",
 "kitchen": "Close-up of hands slicing a red pepper on a wooden board, then sweeping the pieces into a hot pan, sizzling oil",
 "train": "A steam locomotive crosses a stone viaduct in a green valley, thick white smoke, the camera flies alongside, loud chuffing and a whistle"}
PROMPT = PROMPTS[a.prompt]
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
    d = W / "models" / Path(name).name; d.parent.mkdir(exist_ok = True); why = []
    if d.exists(): return d
    for rp in [repo, *TWINS.get(repo, [])]:
        info = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{rp}/paths-info/main", data = json.dumps({"paths": [name]}).encode(), headers = {"Content-Type": "application/json", "User-Agent": "hubpin"}), timeout = 60))[0]; want = info["lfs"]["oid"]
        for b in (base, "https://huggingface.co"):
            t = time.time(); part = Path(f"{d}.part"); part.unlink(missing_ok = True)
            try:
                ranges(f"{b}/{rp}/resolve/main/{name}", part, info["size"]); t1 = time.time()
                if sha(part) != want: raise RuntimeError("wrong sha256")
                os.replace(part, d); say(f"{name} {d.stat().st_size / GIB:.2f} GiB from {rp} {'the Hub itself' if b != base else 'as pinned'}, {t1 - t:.0f} s, sha256 right"); R.setdefault("got", {})[name] = [rp, b == base, round(t1 - t)]; return d
            except Exception as x: why.append(f"{rp} {b == base}: {x!r}"[:200]); say(why[-1])
    raise RuntimeError(f"{name}: {why}")
def busy(): return max([num(f) or 0 for f in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")] or [-1])
def png(path, w, h, rows):
    def c(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows), 4)) + c(b"IEND", b""))
def keep(avi, name, n = 8):
    """Eight evenly spaced frames of an uncompressed AVI (bottom-up BGR24) as PNG, its float sound as WAV, a hash of all of it."""
    b = memoryview(avi.read_bytes()); fmt, vid, aud = [], [], bytearray(); at = 12
    while at + 8 <= len(b):
        k, z = bytes(b[at:at + 4]), struct.unpack_from("<I", b, at + 4)[0]
        if k == b"LIST": at += 12; continue
        if k == b"strf": fmt.append(bytes(b[at + 8:at + 8 + z]))
        elif k[2:] in (b"db", b"dc"): vid.append((at + 8, z))
        elif k[2:] == b"wb": aud += b[at + 8:at + 8 + z]
        at += 8 + z + (z & 1)
    w, h = struct.unpack_from("<ii", fmt[0], 4); h = abs(h); st = (w * 3 + 3) // 4 * 4; d = OUTC / name; d.mkdir(parents = True, exist_ok = True); hv = hashlib.sha256()
    for p0, z in vid: hv.update(b[p0:p0 + z])
    for i in range(n):
        f = round(i * (len(vid) - 1) / (n - 1)); p0, z = vid[f]; rows = []
        if z != st * h: raise ValueError(f"frame of {z} bytes for {w}x{h}")
        for y in range(h - 1, -1, -1):
            r = bytearray(b[p0 + y * st:p0 + y * st + w * 3]); r[0::3], r[2::3] = r[2::3], r[0::3]; rows.append(bytes(r))
        png(d / f"f{f:03d}.png", w, h, rows)
    if len(fmt) > 1 and aud: (d / "sound.wav").write_bytes(b"RIFF" + struct.pack("<I", 20 + len(fmt[1]) + 8 + len(aud)) + b"WAVEfmt " + struct.pack("<I", len(fmt[1])) + fmt[1] + b"data" + struct.pack("<I", len(aud)) + bytes(aud))
    return {"frames": len(vid), "size": [w, h], "video_sha": hv.hexdigest()[:16], "sound_sha": hashlib.sha256(aud).hexdigest()[:16], "sound_bytes": len(aud)}
def cell(name, dit, m, exe, size, steps):
    """One clip up to the end of its last step, then the engine is ended: the decode is not measured."""
    w, h, f = size.split("x"); idle = []
    for _ in range(8): idle.append(busy()); time.sleep(0.25)
    cmd = [exe, "--mode", "vid_gen", "--diffusion-model", m[base_of(dit)], "--vae", m["vae"], "--audio-vae", m["avae"], "--llm", m["te"], "--prompt", PROMPT, "--cfg-scale", "1.0", "--width", w, "--height", h, "--video-frames", f, "--fps", "24", "--steps", steps, "--sampling-method", "res_multistep", "--scheduler", "simple", "--flow-shift", "12", "--seed", a.seed, "--rng", "cpu", "--lossless-video", "--output", W / f"{name}.avi", *(["--type", "f16"] if dit == "16bit-f16" else []), "--offload-to-cpu", "--flash-attn", "off,diffusion=on,te=auto", "--max-vram", a.vram, "-v"]
    r = {"cell": name, "dit": dit, "busy_before": idle}; e = dict(ENV); e["LD_LIBRARY_PATH"] = str(Path(exe).parent); log = open(LOGS / f"{name}.log", "wb"); c0 = card(); peak = 0; t0 = time.time(); left = a.budget * 60 - (t0 - T0)
    q = subprocess.Popen([*map(str, cmd)], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, env = e, cwd = str(Path(exe).parent)); stop = threading.Timer(max(5, left), q.kill); stop.start(); seen, ev, txt = 0, [], b""
    while (b := os.read(q.stdout.fileno(), 65536)):
        now = time.time() - t0; log.write(b); txt += b; c = card(); peak = max(peak, c["vram_used"] + c["gtt_used"] - c0["vram_used"] - c0["gtt_used"])
        for n in re.findall(rb"(\d+)/(\d+) - ", txt[-4000:]):
            if int(n[1]) == steps and int(n[0]) > seen: seen = int(n[0]); ev.append(round(now, 2))
    r["rc"] = q.wait(); r["clip_s"] = round(time.time() - t0, 1); stop.cancel(); log.close(); s = txt.decode("utf-8", "replace").replace("\r", "\n")
    r.update(steps_seen = seen, step_end_s = ev, step_s = [round(y - x, 2) for x, y in zip(ev, ev[1:])], card_and_shared_gib = round(peak / GIB, 2), types = [x.strip()[-200:] for x in s.splitlines() if "Diffusion model weight type stat" in x], lines = [x.strip()[-220:] for x in s.splitlines() if re.search(r"ggml_vulkan: 0|version:|compute buffer|segments|get_learned_condition completed|sampling completed|decod|flash attention|\[E|out of memory|upcoming", x)][:25], tail = None if r["rc"] == 0 else s[-1200:])
    try: r["clip"] = keep(W / f"{name}.avi", name); (W / f"{name}.avi").unlink()
    except Exception as x: r["clip"] = {"error": repr(x)[:200]}
    R["cells"].append(r); save(); say(json.dumps({k: v for k, v in r.items() if k not in ("lines", "tail")})); return r
try:
    try: import torch; R["torch"] = torch.__version__
    except Exception as x: R["torch"] = repr(x)[:80]
    R["host"] = {**{k: round(v / 2**20, 1) for k, v in table("/proc/meminfo").items() if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")}, "card_gib": {k: round(v / GIB, 2) for k, v in card().items()}, "kernel": os.uname().release, "swappiness": num("/proc/sys/vm/swappiness"), "disk": subprocess.run(["df", "-hT", str(W)], capture_output = True, text = True).stdout.splitlines()[-1:]}; save(); say(json.dumps(R["host"]))
    d = W / "engine"
    if not d.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(W / ZIP), REL + ZIP], check = True, env = ENV); zipfile.ZipFile(W / ZIP).extractall(d)
    exe = next(x for x in d.rglob("sd-cli") if x.is_file()); exe.chmod(0o755); R["engine"] = {"tag": TAG, "zip_sha256": sha(W / ZIP), "devices": subprocess.run([str(exe), "--list-devices"], capture_output = True, text = True, env = {**ENV, "LD_LIBRARY_PATH": str(exe.parent)}).stdout[-600:]}; save(); say(R["engine"]["devices"].strip())
    import hubpin; base = hubpin.start(); m = {k: fetch(base, *v) for k, v in FILES.items()}; R["weights_gib"] = {k: round(v.stat().st_size / GIB, 2) for k, v in m.items()}; R["fetch_s"] = round(time.time() - T0); save()
    for i, c in enumerate(a.cells.split(",")): cell(f"{i}_{c}", c, m, exe, a.size, a.steps)
    R["done"] = True
except Exception as x: import traceback; R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
save(); shutil.rmtree(W, ignore_errors = True)
