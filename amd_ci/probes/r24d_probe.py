#!/usr/bin/env python3
"""Radeon 8060S over Studio's HTTP routes, everything on Auto.
S0 / S  /api/system on base / head; on head also the download plan of each row (files, precision, size).
Parts (a new server each): L25I, L25G  LTX-2.5 full model / GGUF, 1280x704, 121 frames;  L23I, L23G  LTX-2.3 distilled 16-bit file / GGUF, 768x512, 121 frames;  L2  LTX-2 base, one clip;  QI  LTX-2.5 full model, eight prompts.
A digit at the end names the start: "S0,S,L25I1,L25G1,L25G2,L25I2"."""
import argparse, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r24d"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "S0,S,L25I1,L25G1,L25G2,L25I2")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R24D_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24d"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r24d-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), GPU_PINNED_MIN_XFER_SIZE = "4194304")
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
KEEP = re.compile(r"transformer_quant|\.loaded|out of memory|OutOfMemory|load_failed|offload|int8_attention|ltx25_te|prequant|unified|Traceback|refus|parity probe", re.I)
Q23, Q25 = "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"
M = {"L25I": ("unsloth/LTX-2.5-FP8", {}, (1280, 704), {}),
     "L25G": ("unsloth/LTX-2.5-GGUF", dict(model_kind = "gguf", gguf_filename = Q25), (1280, 704), {}),
     "QI": ("unsloth/LTX-2.5-FP8", {}, (1280, 704), {}),
     "L23I": ("Lightricks/LTX-2.3", dict(model_kind = "single_file", gguf_filename = "ltx-2.3-22b-distilled.safetensors"), (768, 512), {}),
     "L23G": ("unsloth/LTX-2.3-GGUF", dict(model_kind = "gguf", gguf_filename = Q23), (768, 512), {}),
     "L2": ("Lightricks/LTX-2", {}, (768, 512), {})}
VID = [("Lightricks/LTX-2.5-Diffusers", {}), ("unsloth/LTX-2.5-FP8", {}), ("unsloth/LTX-2.5-GGUF", M["L25G"][1]), ("Lightricks/LTX-2.5", dict(model_kind = "single_file", gguf_filename = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors")),
       ("Lightricks/LTX-2.3", M["L23I"][1]), ("unsloth/LTX-2.3-GGUF", M["L23G"][1]), ("Lightricks/LTX-2", {}), ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", {}), ("Wan-AI/Wan2.1-T2V-14B-Diffusers", {}), ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v", {})]
IMG = ["unsloth/Qwen-Image-2512", "unsloth/Qwen-Image", "unsloth/Qwen-Image-Edit-2511", "unsloth/HiDream-I1-Full", "unsloth/HiDream-I1-Dev", "hunyuanvideo-community/HunyuanImage-2.1-Diffusers", "ideogram-ai/Ideogram-4.6-dev"]


class Watch(threading.Thread):
    """Lowest available RAM and most swap in use of the whole PC."""
    def __init__(self): super().__init__(daemon = True); self.low, self.swap, self.on = None, 0.0, True
    def run(self):
        import psutil
        while self.on:
            m, s = psutil.virtual_memory().available / 2**30, psutil.swap_memory().used / 2**30
            self.low = m if self.low is None else min(self.low, m); self.swap = max(self.swap, s); time.sleep(0.5)
    def take(self): v = {"ram_low_gib": self.low and round(self.low, 1), "swap_max_gib": round(self.swap, 1)}; self.low, self.swap = None, 0.0; return v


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
    out.with_name(f"{x['arm']}_p{i}.mp4").write_bytes(c.video_file(q["video"]["id"])); print(x["arm"], k["s"], flush = True)


def system(c, x, plans):
    for _ in range(90):
        if ((c.get("/api/system").get("gpu") or {}).get("devices")): break
        time.sleep(1)
    time.sleep(5); s = c.get("/api/system"); x["system"] = {"memory": s.get("memory"), "gpu": s.get("gpu"), **{k: s[k] for k in s if re.search("tier|stream|quant", k)}}; x["plans"] = {}
    for f, rows in ((c.video_download_plan, VID), (c.images_download_plan, [(m, {}) for m in IMG])) if plans else ():
        for m, kw in rows:
            try: x["plans"][m] = f(m, **kw)
            except Exception as e: x["plans"][m] = err(e)
            print("PLAN", m, json.dumps(x["plans"][m])[:1500], flush = True); save()
    print(x["arm"], "SYSTEM", json.dumps(x["system"])[:2500], flush = True)


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    if (time.time() - T0) / 60 > LIM: r["runs"].append({"arm": arm, "error": "time limit"}); save(); return
    x = {"arm": arm, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": disk(), "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; w = Watch(); w.start()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        if arm in ("S0", "S"): return system(c, x, arm == "S")
        kind = arm.rstrip("0123456789") if arm != "L2" else arm; kind = kind if kind in M else arm[:-1]
        model, kw, size, gen = M[kind]; time.sleep(8); t = time.time(); c.video_load(model, timeout = 6000, poll = 0.2, **kw); st = c.video_status()
        x["load"] = {"s": round(time.time() - t, 1), "disk_free_gb": disk(), **w.take(), "status": {k: v for k, v in st.items() if k in ("base_repo", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_optims", "attention_backend", "resolved", "vram")}}
        print(arm, json.dumps(x["load"])[:1500], flush = True); save()
        for i in range({"L2": 1, "QI": 8}.get(kind, 2)): clip(c, x, i, size, **gen); x["clips"][-1].update(w.take()); save()
    except Exception as ex: x["error"] = err(ex)
    finally:
        w.on = False; time.sleep(1); stop(srv)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["events"] = [l[:460] for l in L if KEEP.search(l)][:60]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; r["disk_free_gb"] = disk(); print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "_LTX25: 72.0" in (d / "core/inference/media_fit_rows.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        for part in a.order.split(","):
            if disk() < 80:
                for d in (tmp / "hf/hub").glob("models--*"):
                    if not any(q in d.name for q in ({"L25": ("2.5",), "L23": ("2.3", "LTX-2--", "LTX-2-FP8")}.get(part[:3], ("LTX-2",)))): shutil.rmtree(d, ignore_errors = True); print("dropped", d.name, disk(), flush = True)
            serve(part, base if part == "S0" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
