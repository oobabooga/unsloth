#!/usr/bin/env python3
"""Radeon 8060S (Linux): Wan 2.2 5B Q4_K_M, 1280x704, 49 frames through Studio at 8 and 20 steps, with its speed ways on and off, and plain diffusers on the same noise."""
import argparse, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r31z"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan", default = "on,plain,off"); p.add_argument("--lim", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r31z"; tmp.mkdir(parents = True, exist_ok = True); pw = "r31z-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
FOX = "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming."
OFF = {"UNSLOTH_VIDEO_VAE_HALF": "0", "UNSLOTH_VIDEO_WAN_TIME_ROWS": "0", "UNSLOTH_VAE_FUSED": "0", "UNSLOTH_DIFFUSION_WAN_FUSED_ADALN": "0"}
# arm: (extra environment, load fields, clips = (seed, steps))
ARMS = {"on": ({}, {}, [(42, 8), (42, 20), (43, 8), (44, 8), (45, 8)]), "off": (OFF, {"speed_mode": "off"}, [(42, 8), (43, 8)])}


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    more, fields, clips = ARMS[arm]; x = {"arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; keep = tmp / f"keep_{arm}"; keep.mkdir(exist_ok = True)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw, R31Z_KEEP = str(keep), **more)
    srv = subprocess.Popen([sys.executable, str(H / "keep.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.video_load("unsloth/Wan2.2-TI2V-5B-GGUF", gguf_filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf", timeout = 2400, poll = 0.3, **fields)
        st = c.video_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "text_encoder_quant", "speed_mode", "speed_optims", "attention_backend", "transformer_quant")}; print(arm, "LOAD", json.dumps(x["status"]), flush = True); save()
        for i, (seed, steps) in enumerate(clips):
            if (time.time() - T0) / 60 > a.lim: x["cut"] = i; break
            t = time.time(); k = {"seed": seed, "steps": steps}; x["clips"].append(k); c.video_generate(FOX, width = 1280, height = 704, num_frames = 49, seed = seed, steps = steps)
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 1800 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.5)
            k["s"] = round(time.time() - t, 1)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            f = out.with_name(f"studio_{arm}_seed{seed}_{steps}.mp4"); f.write_bytes(c.video_file(q["video"]["id"])); k["file"] = f.name; g = keep / f"clip{i}.pt"; k["kept"] = g.exists(); g.exists() and shutil.copy(g, f.with_suffix(".pt")); print(arm, json.dumps(k), flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


def plain():
    x = {"arm": "plain", "clips": []}; r["runs"].append(x); k = out.with_name("studio_on_seed42_8.pt")
    if not k.exists(): x["error"] = "no latents kept"; return
    q = subprocess.run([sys.executable, str(H / "plain.py"), str(k), str(out.parent), "decode,q4,bf16"], env = dict(env, HF_ENDPOINT = hubpin.start()), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 3000)
    out.with_name("plain.log").write_text(q.stdout[-60000:], encoding = "utf-8"); x["lines"] = [l for l in q.stdout.splitlines() if l.startswith("PLAIN")]; x["rc"] = q.returncode; print(*x["lines"], sep = "\n", flush = True)
    if q.returncode or any("ERROR" in l for l in x["lines"]): x["error"] = "plain: " + q.stdout[-900:]; print(x["error"], flush = True)
    save()


try:
    import torch
    from importlib.metadata import version
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["versions"] = {}
    for n in ("diffusers", "transformers", "torchao", "peft", "gguf"):
        try: r["versions"][n] = version(n)
        except Exception as e: r["versions"][n] = repr(e)[:80]
    print(json.dumps(r), flush = True)
    if a.state == "head":
        be = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"
        for arm in a.plan.split(","): plain() if arm == "plain" else serve(arm, be)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
