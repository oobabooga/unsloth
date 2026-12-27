#!/usr/bin/env python3
"""Radeon 8060S: a maker's NVFP4 picture file picked in a default install, main against the patched tree."""
import argparse, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r32s"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
WIN = os.name == "nt"; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r32s"; tmp.mkdir(parents = True, exist_ok = True); pw = "r32s-" + secrets.token_hex(8); O = out.parent / "r32s"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); base = head.parent / "base"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
PICK = dict(model_path = "black-forest-labs/FLUX.2-klein-4b-nvfp4", gguf_filename = "flux-2-klein-4b-nvfp4.safetensors", model_kind = "single_file"); OWN = dict(model_path = "unsloth/Z-Image-Turbo-NVFP4")
ASK = ("A red vintage bicycle leans against a white wall in a sunny street, a cat sleeps beside it, photo.", "A wooden sign in a forest that says OPEN, morning fog, photo.", "A lighthouse on a cliff in a storm, oil painting.")


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL); srv.wait(60); return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(tree):
    from studio_client import StudioClient
    name = tree; x = {"name": tree, "pictures": []}; r["runs"].append(x); lp = tmp / f"server_{name}.log"; be = {"main": base, "patch": head}[tree] / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{tree}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")
    def ask(f, **k):
        try: return [200, f(**k)]
        except Exception as ex: return [getattr(ex, "status", None), str(getattr(ex, "detail", ex))[:400]]
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 1800)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); x["own"] = ask(c.images_load, wait = False, **OWN); x["plan"] = ask(c.images_download_plan, **PICK); t = time.time(); x["load"] = ask(c.images_load, timeout = 2400, poll = 0.5, **PICK); x["load_s"] = round(time.time() - t, 1); print(name, json.dumps(x)[:2500], flush = True); save()
        if x["load"][0] == 200:
            s = c.images_status(); x["status"] = {k: s.get(k) for k in ("repo_id", "gguf_filename", "model_kind", "device", "dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "resolved")}; print(name, "STATUS", json.dumps(x["status"])[:2500], flush = True)
            for i, q in enumerate(ASK):
                t = time.time(); d = c.images_generate(q, width = 1024, height = 1024, steps = 4, seed = 42); f = O / f"{name}_{i}.png"; f.write_bytes(c.images_file(d["images"][0]["id"])); from PIL import Image, ImageStat
                x["pictures"].append([round(time.time() - t, 1), round(max(ImageStat.Stat(Image.open(f).convert("RGB")).stddev), 1)]); print(name, "picture", x["pictures"][-1], flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in log().splitlines() if "assword" not in l and pw not in l] if lp.exists() else []; (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch; r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True); assert (base / "studio").is_dir(), base
    for tree in ("main", "patch"): serve(tree)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
