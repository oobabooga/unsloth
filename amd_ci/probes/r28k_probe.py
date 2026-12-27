#!/usr/bin/env python3
"""MiniMax-H3 GGUF through the published Vulkan engine alone, the process held to the free RAM of a 32 GB PC (cgroup), to find the RAM it needs when its text encoder is freed before the denoiser. Head state only."""
import argparse, base64, glob, hashlib, json, os, re, shutil, socket, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "r28k"))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out")
p.add_argument("--cells", default = "N14,M14,R14"); p.add_argument("--size", default = "512x288x39"); p.add_argument("--steps", type = int, default = 3); p.add_argument("--dit", default = "Q4_K"); p.add_argument("--budget", type = float, default = 45)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "args": vars(a), "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = T1 = time.time(); GIB = 2**30
W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r28k_work"; W.mkdir(parents = True, exist_ok = True); LOGS = out.parent / "r28k_logs"; LOGS.mkdir(parents = True, exist_ok = True)
TAG = "master-982-0518b34-ua1f8282"; ZIP = f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"; REL = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/"
FILES = {"dit": f"minimax_h3_fl2va_pruned-{a.dit}.gguf", "te": "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "vae": "vae/official/minimax_h3_video_vae_fp16.safetensors", "avae": "vae/official/minimax_h3_audio_vae_fp32.safetensors"}
PROMPT2 = "A red fox walks through fresh snow at the edge of a forest, handheld camera, wind and soft steps"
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
class Watch(threading.Thread):
    def __init__(s, pid, limit): super().__init__(daemon = True); s.pid, s.limit, s.on, s.rows, s.cg = pid, limit, True, [], None; s.t0 = time.time(); s.vm0 = table("/proc/vmstat"); s.card0 = card()
    def read(s):
        if s.cg is None:
            try: c = "/sys/fs/cgroup" + open(f"/proc/{s.pid}/cgroup").read().strip().split("::")[-1]; s.cg = c if s.limit is None or "r28k" in c else None
            except OSError: pass
        io, vm, c = table(f"/proc/{s.pid}/io"), table("/proc/vmstat"), card(); st = table(f"{s.cg}/memory.stat") if s.cg and "r28k" in s.cg else {}; own = table(f"/proc/{s.pid}/status") if False else {}
        try: own = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open(f"/proc/{s.pid}/status") if l.startswith(("RssAnon", "RssFile", "RssShmem", "VmSwap"))}
        except (OSError, ValueError): pass
        g = lambda v: None if v is None else round(v / GIB, 3)
        cur = num(f"{s.cg}/memory.current") if st else None; file = st.get("inactive_file", 0) + st.get("active_file", 0)
        return {"t": round(time.time() - s.t0, 1), "read": g(io.get("read_bytes")), "anon": g(own.get("RssAnon")), "file": g(own.get("RssFile")), "vmswap": g(own.get("VmSwap")), "cg_anon": g(st.get("anon")), "cg_file": g(st.get("file")), "cg_kernel": g(st.get("kernel")), "cg_swap": g(num(f"{s.cg}/memory.swap.current")) if st else None,
                "cg_out": st.get("pswpout"), "cg_in": st.get("pswpin"), "refault": g((st.get("workingset_refault_file") or 0) * 4096) if st else None, "free": g(s.limit - (cur - file)) if s.limit and cur is not None else None, "avail": g(table("/proc/meminfo").get("MemAvailable", 0) * 1024),
                "host_out": g((vm.get("pswpout", 0) - s.vm0.get("pswpout", 0)) * 4096), "vram": g(c["vram_used"] - s.card0["vram_used"]), "gtt": g(c["gtt_used"] - s.card0["gtt_used"]), "sum": g((own.get("RssAnon") or 0) + (own.get("RssShmem") or 0) + max(0, c["gtt_used"] - s.card0["gtt_used"]))}
    def run(s):
        while s.on:
            try: s.rows.append(s.read())
            except Exception as e: s.rows.append({"t": round(time.time() - s.t0, 1), "err": repr(e)[:200]})
            time.sleep(0.2)
def cell(name, m, exe, size, steps):
    # Q = server with --mmap and the limit; T = server, two prompts, no limit, S = the same with the limit; N = no limit, M = limit and --mmap, R = limit and the flags without --mmap, U = no limit and --mmap; digits = GiB of the card the engine may use; "@13" = another RAM limit
    k = re.fullmatch(r"([NMRUSTQ])(\d+)(?:@(\d+))?(?:\.(\d))?", name); arm, vram, lim = k[1], k[2], float(k[3] or 28); lim = None if arm in "NUT" else int(lim * GIB); w, h, f = size.split("x"); name = f"{name}_{size}"
    for x in m.values():
        fd = os.open(x, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    clip = W / f"{name}.avi"; clip.unlink(missing_ok = True)
    cmd = [exe, "--mode", "vid_gen", "--diffusion-model", m["dit"], "--vae", m["vae"], "--audio-vae", m["avae"], "--llm", m["te"], "--prompt", PROMPT, "--cfg-scale", "1.0", "--width", w, "--height", h, "--video-frames", f, "--fps", "24", "--steps", steps, "--sampling-method", "res_multistep", "--scheduler", "simple", "--seed", "42", "--rng", "cpu", "--output", clip, "--offload-to-cpu", "--flash-attn", "off,diffusion=on,te=auto", "--max-vram", vram, "-v", *(["--mmap"] if arm in "MUQ" else [])]
    pre = ["systemd-run", "--user", "--scope", "-q", f"--unit=r28k-{os.getpid()}-{re.sub('[^A-Za-z0-9]', '', name)}-{int(time.time())}", "-p", f"MemoryMax={lim}", "-p", "MemorySwapMax=8G"] if lim else []
    r = {"cell": name, "ram_limit_gib": lim and lim / GIB, "cached_gib_before": round(table("/proc/meminfo").get("Cached", 0) / 2**20, 1)}; e = dict(ENV); e["LD_LIBRARY_PATH"] = str(Path(exe).parent); ev = []; txt = b""
    srv = arm in "STQ"
    if srv:
        with socket.socket() as z: z.bind(("127.0.0.1", 0)); port = z.getsockname()[1]
        i = cmd.index("--diffusion-model"); cmd = [str(Path(exe).parent / "sd-server"), "--listen-ip", "127.0.0.1", "--listen-port", port, *cmd[i:cmd.index("--prompt")], "--rng", "cpu", "--offload-to-cpu", "--flash-attn", "off,diffusion=on,te=auto", "--max-vram", vram, "-v", *(["--mmap"] if arm == "Q" else [])]; os.chmod(cmd[0], 0o755)
    log = open(LOGS / f"{name}.log", "wb"); q = subprocess.Popen([*pre, *map(str, cmd)], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, env = e, cwd = str(Path(exe).parent)); w8 = Watch(q.pid, lim); w8.start(); stop = threading.Timer(max(60, a.budget * 60 - (time.time() - T1)), q.kill); stop.start(); seen = 0; two = []
    def ask(path, body = None, t = 60): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = t))
    def serve():
        try:
            for _ in range(600):
                try: ask("/sdcpp/v1/capabilities", t = 5); break
                except Exception:
                    if q.poll() is not None: raise RuntimeError("the server ended")
                    time.sleep(0.5)
            for i, text in enumerate((PROMPT, PROMPT2)):
                at = time.time(); n0 = len(w8.rows); j = ask("/sdcpp/v1/vid_gen", {"prompt": text, "width": int(w), "height": int(h), "video_frames": int(f), "fps": 24, "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": steps, "sample_method": "res_multistep", "scheduler": "simple"}, "output_format": "avi", "output_compression": 90, "seed": 42})["id"]
                while (d := ask(f"/sdcpp/v1/jobs/{j}", t = 300)).get("status") not in ("completed", "failed", "cancelled"): time.sleep(0.4)
                z = d.get("result") or {}; b = base64.b64decode(z["b64_json"]) if z.get("b64_json") else urllib.request.urlopen(f"http://127.0.0.1:{port}{z['media_url']}", timeout = 300).read() if z.get("media_url") else b""
                part = [x for x in w8.rows[n0:] if "err" not in x]; pick = lambda key, fn: fn([x[key] for x in part if x.get(key) is not None], default = None)
                two.append({"s": round(time.time() - at, 1), "status": d.get("status"), "error": str(d.get("error"))[:300] if d.get("error") else None, "sha": hashlib.sha256(b).hexdigest()[:16] if b else None, "anon": pick("anon", max), "gtt": pick("gtt", max), "sum": pick("sum", max), "free": pick("free", min), "swap": pick("cg_swap", max)}); clip.write_bytes(b)
        except Exception as x: two.append({"error": repr(x)[:300]})
        finally: q.terminate()
    if srv: threading.Thread(target = serve, daemon = True).start()
    while (b := os.read(q.stdout.fileno(), 65536)):
        log.write(b); txt += b
        for n in re.findall(rb"(\d+)/(\d+) - ", txt[-4000:]):
            if int(n[1]) == steps and int(n[0]) > seen and not srv: seen = int(n[0]); ev.append({"step": seen, **w8.read()})
    r["rc"] = q.wait(); stop.cancel(); w8.on = False; w8.join(3); log.close(); s = txt.decode("utf-8", "replace").replace("\r", "\n"); rows = [x for x in w8.rows if "err" not in x]
    top = lambda key: max([x[key] for x in rows if x.get(key) is not None], default = None); low = lambda key: min([x[key] for x in rows if x.get(key) is not None], default = None)
    r.update(two = two, sum_peak = top("sum"), wall_s = round(time.time() - w8.t0, 1), steps_seen = seen, step_end_s = [x["t"] for x in ev], step_s = [round(y["t"] - x["t"], 1) for x, y in zip(ev, ev[1:])], read_per_step_gib = [round((y["read"] or 0) - (x["read"] or 0), 2) for x, y in zip(ev, ev[1:])], read_total_gib = top("read"), peak_anon = top("anon"), peak_file = top("file"), cg_anon = top("cg_anon"), cg_file = top("cg_file"), cg_swap_peak = top("cg_swap"),
             cg_pages_out = (rows[-1]["cg_out"] if rows and rows[-1]["cg_out"] is not None else top("cg_out")), cg_pages_in = top("cg_in"), refault_file_gib = top("refault"), least_free_gib = low("free"), host_swap_out_gib = top("host_out"), host_avail_low = low("avail"), vram_peak = top("vram"), gtt_peak = top("gtt"), limit_seen = w8.cg if lim else None, errs = [x["err"] for x in w8.rows if "err" in x][:3],
             times = re.findall(r"((?:get_learned_condition|sampling|decode\w*|generate\w*) completed[^\n]{0,60})", s)[:8], lines = [x.strip()[-260:] for x in s.splitlines() if re.search(r"mmap|memory-mapped|idle weights|max.vram|out of memory|\[E|ERROR|uma:|graph cut|released \d", x, re.I)][:40], tail = s[-1500:] if q.returncode else None,
             clip_mb = round(clip.stat().st_size / 2**20, 2) if clip.exists() else None, clip_sha = sha(clip)[:16] if clip.exists() else None)
    (LOGS / f"{name}.trace.json").write_text(json.dumps(rows)); R["cells"].append(r); save(); say(json.dumps({k: v for k, v in r.items() if k not in ("lines", "tail")})); return r
try:
    try: import torch; R["torch"] = torch.__version__
    except Exception as x: R["torch"] = repr(x)[:80]
    R["host"] = {**{k: round(v / 2**20, 1) for k, v in table("/proc/meminfo").items() if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")}, "card_gib": {k: round(v / GIB, 2) for k, v in card().items()}, "kernel": os.uname().release, "swappiness": num("/proc/sys/vm/swappiness"), "disk": subprocess.run(["df", "-hT", str(W)], capture_output = True, text = True).stdout.splitlines()[-1:]}; save(); say(json.dumps(R["host"]))
    d = W / "engine"
    if not d.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(W / ZIP), REL + ZIP], check = True, env = ENV); zipfile.ZipFile(W / ZIP).extractall(d)
    exe = next(x for x in d.rglob("sd-cli") if x.is_file()); exe.chmod(0o755); R["engine"] = {"tag": TAG, "zip_sha256": sha(W / ZIP), "devices": subprocess.run([str(exe), "--list-devices"], capture_output = True, text = True, env = {**ENV, "LD_LIBRARY_PATH": str(exe.parent)}).stdout[-600:]}; save(); say(R["engine"]["devices"].strip())
    import hubpin; base = hubpin.start(); m = {k: fetch(base, "unsloth/MiniMax-H3-GGUF", v) for k, v in FILES.items()}; R["weights_gib"] = {k: round(v.stat().st_size / GIB, 2) for k, v in m.items()}; R["fetch_s"] = round(time.time() - T0); save()
    T1 = time.time()
    for c in a.cells.split(","):
        # NAME or NAME:SIZE:STEPS; "+" in front = a long cell, only when every cell before it finished and the limit was read back
        long = c.startswith("+"); n, *o = c.lstrip("+").split(":"); size, steps = (o[0], int(o[1])) if o else (a.size, a.steps)
        good = bool(R["cells"]) and all(x["clip_sha"] and (x["limit_seen"] or not x["ram_limit_gib"]) for x in R["cells"] if x["cell"][0] in "NT")
        if time.time() - T1 > a.budget * 60 - 120 or (long and not good): R.setdefault("left_out", []).append(c); say("left out", c, "budget" if good else "a cell before it failed"); continue
        cell(n, m, exe, size, steps)
    R["done"] = True
except Exception as x: import traceback; R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
save(); shutil.rmtree(W, ignore_errors = True)
