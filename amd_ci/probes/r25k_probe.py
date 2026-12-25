#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes, everything on Auto, a new Studio home and a new user folder for every start.
An arm = model L (LTX-2.5 INT8, 1280x704, 121 frames, two clips), K (Krea-2, two pictures), Q (Qwen-Image-2512, two pictures of 8 steps) + tree B (merge base) / H (change) + number; number 0 = load only (brings the download).
A letter before the number = a Studio home that is kept: KBx1 new, KBx2 its next start at once after the server ended, KBx3p the same after a pause of 120 s. vm_ARM.log: paging, compaction and pressure counters every second."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r25k"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "LB0,LB1,LH1,LH2,LB2,KB0,KB1,KH1,KH2,KB2,QB0,QH1,QB1")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R25K_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r25k"; tmp.mkdir(parents = True, exist_ok = True); pw = "r25k-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", GPU_PINNED_MIN_XFER_SIZE = "4194304")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
disk = lambda: round(shutil.disk_usage(tmp).free / 1e9, 1)
err = lambda e: str(getattr(e, "detail", e))[:900]
PROMPTS = [
    "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.",
    "A paper boat drifts down a rain-soaked city gutter at dusk, neon reflections rippling; distant traffic and rain patter.",
    "A glassblower turns a glowing orange vase over a furnace in a dim workshop, sparks drifting; the roar of the flame.",
    "A wooden sailing boat leans into the wind on a bright blue bay, spray over the bow; flapping canvas and gulls.",
    "A brown horse gallops along a wet beach at sunset, sand flying from its hooves; steady hoofbeats and surf.",
    "A baker pulls a tray of round loaves out of a brick oven and sets it on a floury table; crackling crust and quiet kitchen noise.",
    "A yellow tram climbs a steep cobbled street between tiled houses, people wait at the stop; a bell and grinding wheels.",
    "A campfire burns beside a mountain lake at night, embers rising towards the stars; crackling wood and crickets.",
]
KEEP = re.compile(r"transformer_quant|\.loaded|out of memory|OutOfMemory|load_failed|offload|int8_attention|ltx25_te|prequant|unified|tile|race|host linear|staged|Traceback|refus|parity probe", re.I)
M = {"L": "unsloth/LTX-2.5-FP8", "K": "unsloth/Krea-2-Turbo", "Q": "unsloth/Qwen-Image-2512"}
DROP = {"L": ("LTX",), "K": ("Krea",), "Q": ("Qwen",)}


class Watch(threading.Thread):
    """Lowest available RAM and most swap in use of the whole PC."""
    def __init__(self): super().__init__(daemon = True); self.low, self.swap, self.on = None, 0.0, True
    def run(self):
        import psutil
        while self.on:
            m, s = psutil.virtual_memory().available / 2**30, psutil.swap_memory().used / 2**30
            self.low = m if self.low is None else min(self.low, m); self.swap = max(self.swap, s); time.sleep(0.5)
    def take(self): v = {"ram_low_gib": self.low and round(self.low, 1), "swap_max_gib": round(self.swap, 1)}; self.low, self.swap = None, 0.0; return v


def vm():
    """GiB of free, cached, dirty, writeback and free-in-2-MiB-blocks memory; then running totals: compaction, direct reclaim, major faults, pressure (s)."""
    m = {k.strip(): int(v.split()[0]) / 2**20 for k, v in (l.split(":") for l in open("/proc/meminfo"))}; v = dict(l.split() for l in open("/proc/vmstat")); o = {k: round(m[n], 2) for k, n in (("free", "MemFree"), ("cached", "Cached"), ("dirty", "Dirty"), ("wback", "Writeback"))}
    o["free2m"] = round(sum(int(n) * 2**i * 4 / 2**20 for l in open("/proc/buddyinfo") for i, n in enumerate(l.split()[4:]) if i >= 9), 1)
    for k in ("compact_stall", "compact_fail", "compact_success", "compact_isolated", "pgmajfault", "pgpgin", "pgpgout", "pgmigrate_success"): o[k] = int(v.get(k, 0))
    o["allocstall"] = sum(int(n) for k, n in v.items() if k.startswith("allocstall")); o["scan_direct"] = int(v.get("pgscan_direct", 0))
    for k in ("io", "memory", "cpu"):
        try: o["psi_" + k] = round(int(open("/proc/pressure/" + k).readline().rsplit("=", 1)[1]) / 1e6, 1)
        except Exception: pass
    return o


class Vm(threading.Thread):
    def __init__(self, path): super().__init__(daemon = True); self.f, self.on = open(path, "w", buffering = 1), True
    def run(self):
        while self.on:
            try: self.f.write(json.dumps({"t": round(time.time(), 1), **vm()}) + "\n")
            except Exception as e: self.f.write(repr(e)[:200] + "\n"); return
            time.sleep(1)


def clip(c, x, i, size, **kw):
    t = time.time(); k = {"p": i, "marks": []}; x["clips"].append(k); last = None
    c.video_generate(PROMPTS[i], width = size[0], height = size[1], num_frames = 121, seed = 1234 + i, **kw)
    while True:
        q = c.video_generate_progress(timeout = 300); now = time.time() - t; m = (q.get("phase"), q.get("step"), q.get("total_steps"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 5400: raise RuntimeError("clip timeout")
        time.sleep(0.25)
    k["s"] = round(time.time() - t, 2); save()
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    b = c.video_file(q["video"]["id"]); k["sha"] = hashlib.sha256(b).hexdigest()[:16]; out.with_name(f"{x['arm']}_p{i}.mp4").write_bytes(b); print(x["arm"], k["s"], flush = True)


def picture(c, x, i, **kw):
    t = time.time(); g = c.images_generate(PROMPTS[i].split(";")[0], timeout = 1800, width = 1024, height = 1024, seed = 1234 + i, **kw); s = round(time.time() - t, 2)
    b = c.images_file(g["images"][0]["id"]); out.with_name(f"{x['arm']}_p{i}.png").write_bytes(b)
    from studio_client import decode_png
    x["clips"].append({"p": i, "s": s, "sha": hashlib.sha256(decode_png(b).convert("RGB").tobytes()).hexdigest()[:16]}); print(x["arm"], s, flush = True); save()


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(300)   # the stored INT8 file is finished first (up to 100 s)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def warm(q):
    """Every model file of this part once through the file cache, so that each start finds the same files in RAM."""
    t = time.time(); n = 0; fs = sorted({f.resolve() for d in (tmp / "hf/hub").glob("models--*") if any(z in d.name for z in DROP[q]) for f in d.rglob("*") if f.is_file() and f.stat().st_size > 1 << 20})
    for f in fs:
        with open(f, "rb", buffering = 0) as h:
            b = bytearray(16 << 20)
            while k := h.readinto(b): n += k
    return {"files": len(fs), "gb": round(n / 1e9, 1), "s": round(time.time() - t, 1)}


def serve(arm, be):
    wm = warm(arm[0]) if arm[2:] != "0" else None
    from studio_client import StudioClient
    if arm.endswith("p"): time.sleep(120)
    if (time.time() - T0) / 60 > LIM: r["runs"].append({"arm": arm, "error": "time limit"}); save(); return
    x = {"arm": arm, "t0": time.time(), "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": disk(), "warm": wm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; w = Watch(); w.start(); vw = Vm(out.with_name(f"vm_{arm}.log")); vw.start()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    keep = arm[2].isalpha(); uh = tmp / f"user_{arm[:3] if keep else arm}"; new = not (uh / "studio").exists(); (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), **({"UNSLOTH_STUDIO_PASSWORD": pw} if new else {}))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        vid = arm[0] == "L"; model = M[arm[0]]; c.get("/api/inference/video/gallery" if vid else "/api/inference/images/gallery"); time.sleep(10); t = time.time()
        (c.video_load if vid else c.images_load)(model, timeout = 6000, poll = 0.2); ld = round(time.time() - t, 2); st = c.video_status() if vid else c.images_status()
        x["load"] = {"s": ld, "disk_free_gb": disk(), **w.take(), "status": {k: v for k, v in st.items() if k in ("base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_optims", "attention_backend", "resolved", "vram")}}
        print(arm, json.dumps(x["load"])[:1500], flush = True); save()
        for i in range(0 if arm[-1] == "0" else 2):
            clip(c, x, i, (1280, 704)) if vid else picture(c, x, i, **({"steps": 8} if arm[0] == "Q" else {}))
            x["clips"][-1].update(w.take()); save()
    except Exception as ex: x["error"] = err(ex)
    finally:
        w.on = False; time.sleep(1); t1 = time.time(); stop(srv); x["stop_s"] = round(time.time() - t1, 1); x["end"] = time.time(); vw.on = False; keep or shutil.rmtree(uh, ignore_errors = True)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["events"] = [l[:460] for l in L if KEEP.search(l)][:90]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; r["disk_free_gb"] = disk(); print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "_LTX25_PRERACED" in (d / "core/inference/diffusion_rdna_int8_tile_race.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        for part in a.order.split(","):
            for d in (tmp / "hf/hub").glob("models--*") if disk() < 120 else ():  # the models of the parts before
                if not any(q in d.name for q in DROP[part[0]]) and not any(any(q in d.name for q in DROP[z[0]]) for z in a.order.split(",")[a.order.split(",").index(part):]): shutil.rmtree(d, ignore_errors = True); print("dropped", d.name, disk(), flush = True)
            serve(part, base if part[1] == "B" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
