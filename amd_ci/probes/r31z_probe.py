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
# seed 1000 + n = seed 42's noise as an NVIDIA card with n blocks of 256 threads draws it (RTX 3060: 28 SMs, 4, 6 or 8 blocks each)
NOISE = tmp / "noise"; BLOCKS = (168, 112, 224); PICK = []
ARMS = {"on": ({}, {}, [(1000 + b, 8) for b in BLOCKS]), "off": (OFF, {"speed_mode": "off"}, None), "attn": ({"UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL": "0"}, {}, None), "rows": ({"UNSLOTH_VIDEO_WAN_TIME_ROWS": "0"}, {}, None), "adaln": ({"UNSLOTH_DIFFUSION_WAN_FUSED_ADALN": "0"}, {}, None), "dequant": ({"UNSLOTH_DIFFUSION_GGUF_COMPILE_DEQUANT": "0"}, {}, None), "accum": ({"UNSLOTH_DISABLE_FP16_ACCUM": "1"}, {}, None), "d20": ({}, {}, [(1168, 20), (1112, 20), (1224, 20)]), "s5": ({"R31Z_SHIFT": "5"}, {}, [(1168, 8), (1112, 8), (1224, 8), (1168, 20)]), "rows1": ({}, {}, [(1168, 2)]), "dec": ({"R31Z_SWAP": str(tmp / "swap")}, {}, [(7, 2), (8, 2)])}


def look(f):
    """Red pixels in the lower part of every 6th frame, and how like frame 0 is to the RTX 3060's clip."""
    import av, base64, numpy as np
    ref = np.frombuffer(base64.b64decode((H / "ref.txt").read_text()), np.uint8).reshape(36, 64).astype(float); n = []; like = None
    with av.open(str(f)) as c:
        for i, fr in enumerate(c.decode(video = 0)):
            if i % 6: continue
            x = fr.to_ndarray(format = "rgb24").astype(int); y = x[400:]; n.append(int(((y[..., 0] > y[..., 1] * 2 + 20) & (y[..., 2] > y[..., 1] * 1.3)).sum()))
            if i == 0: g = (x @ np.array([0.299, 0.587, 0.114]))[:x.shape[0] // 36 * 36, :x.shape[1] // 64 * 64]; g = g.reshape(36, g.shape[0] // 36, 64, g.shape[1] // 64).mean((1, 3)); like = round(float(np.corrcoef(g.ravel(), ref.ravel())[0, 1]), 4)
    return n, like


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    more, fields, clips = ARMS[arm]; clips = clips or [(PICK[0], 8)]; x = {"arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; keep = tmp / f"keep_{arm}"; keep.mkdir(exist_ok = True)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw, R31Z_KEEP = str(keep), R31Z_NOISE = str(NOISE), **more)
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
            f = out.with_name(f"studio_{arm}_seed{seed}_{steps}.mp4"); f.write_bytes(c.video_file(q["video"]["id"])); k["file"] = f.name; k["red"], k["like_3060"] = look(f); g = keep / f"clip{i}.pt"; k["kept"] = g.exists(); g.exists() and shutil.copy(g, f.with_suffix(".pt")); print(arm, json.dumps(k), flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


def plain():
    x = {"arm": "plain", "clips": []}; r["runs"].append(x); k = next(out.parent.glob("studio_*_seed1168_*.pt")); (tmp / "swap").mkdir(exist_ok = True); lines = []
    for i, (job, steps, shift) in enumerate((("bf16", 20, 8), ("bf16", 50, 5))):
        q = subprocess.Popen([sys.executable, str(H / "plain.py"), str(k), str(tmp), job, str(steps), str(shift)], env = dict(env, HF_ENDPOINT = hubpin.start()), stdout = open(tmp / f"plain_{job}_{steps}.log", "w"), stderr = subprocess.STDOUT)
        try: rc = q.wait(2400)
        except subprocess.TimeoutExpired: q.kill(); rc = "time limit"
        s = (tmp / f"plain_{job}_{steps}.log").read_text(errors = "replace"); out.with_name(f"plain_{job}_{steps}.log").write_text(s[-30000:]); lines += [l for l in s.splitlines() if l.startswith("PLAIN")]; print(*lines[-3:], sep = "\n", flush = True); z = tmp / f"plain_{job}_{steps}_{shift}.pt"
        if z.exists(): shutil.copy(z, tmp / f"swap/swap{i}.pt"); shutil.copy(z, out.with_name(z.name))
        else: x["error"] = f"{job} rc {rc}: {s[-600:]}"; print(x["error"], flush = True)
        x["lines"] = lines; save()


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
        import numpy as np, cuda_randn
        NOISE.mkdir(exist_ok = True)
        for b in BLOCKS: np.save(NOISE / f"{1000 + b}.npy", cuda_randn.randn(48 * 13 * 44 * 80, 42, b))
        for arm in a.plan.split(","):
            plain() if arm == "plain" else serve(arm, be)
            if arm == "on":
                best = max((c for c in r["runs"][0]["clips"] if c.get("file")), key = lambda c: c["like_3060"]); PICK.append(best["seed"]); r["pick"] = best; print("PICK", json.dumps(best), flush = True); save()
                if "attn" in a.plan and max(best["red"]) < 5000: print("no blocks in the picked clip: the switches are not run", flush = True); break
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
