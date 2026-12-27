#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: published FLUX.1 LoRAs on the native engine, main against the change, and the same file on PyTorch."""
import argparse, base64, hashlib, io, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r34y"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r34y"; tmp.mkdir(parents = True, exist_ok = True); pw = "r34y-" + secrets.token_hex(8); O = out.parent / "r34y"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
FOX = "A red fox sitting in fresh snow in front of a wooden cabin at dusk, warm light in the window, photo"; GIRL = "A young woman with a red umbrella in a rainy street at night, neon signs, anime"; MAN = "Portrait of an old fisherman with a grey beard and a yellow raincoat on a harbour pier, soft overcast light, photo"
X = "XLabs-AI/flux-lora-collection:"; CONV = "_lora_com" + "fy_converted.safetensors"; REAL = "XLabs-AI/flux-RealismLora:lora.safetensors"; PLUSH = "fal/Plushie-Kontext-Dev-LoRA:plushie-kontext-dev-lora.safetensors"
DEV = dict(model_path = "unsloth/FLUX.1-dev-GGUF", gguf_filename = "flux1-dev-Q4_K_M.gguf"); SCH = dict(model_path = "unsloth/FLUX.1-schnell-GGUF", gguf_filename = "flux1-schnell-Q4_K_M.gguf"); KON = dict(model_path = "unsloth/FLUX.1-Kontext-dev-GGUF", gguf_filename = "flux1-kontext-dev-Q4_K_M.gguf")
# shot: (name, prompt, seed, steps, guidance, LoRA or None); "maker" = the same LoRA as its maker converted it for other programs, which works today
D0 = ("dev_plain", MAN, 5, 20, 3.5, None); D1 = ("dev_real", MAN, 5, 20, 3.5, REAL); D2 = ("dev_real_maker", MAN, 5, 20, 3.5, X + "realism" + CONV)
E0 = ("dev_anime_plain", GIRL, 6, 20, 3.5, None); E1 = ("dev_anime", GIRL, 6, 20, 3.5, X + "anime_lora.safetensors"); E2 = ("dev_anime_maker", GIRL, 6, 20, 3.5, X + "anime" + CONV)
S0 = ("schnell_plain", GIRL, 6, 4, 0.0, None); S1 = ("schnell_anime", GIRL, 6, 4, 0.0, X + "anime_lora.safetensors")
P0 = ("kontext_plain", "Convert to plushie style", 7, 20, 2.5, None); P1 = ("kontext_plush", "Convert to plushie style", 7, 20, 2.5, PLUSH)
PLAN = {"a": [("dev_main", "base", "sd_cpp", DEV, [E0, E1, E2, D0, D1, D2]), ("dev_change", "head", "sd_cpp", DEV, [E1, D1, E2]), ("kontext_main", "base", "sd_cpp", KON, [P0, P1]), ("kontext_change", "head", "sd_cpp", KON, [P1]), ("schnell_main", "base", "sd_cpp", SCH, [S0, S1]), ("schnell_change", "head", "sd_cpp", SCH, [S1]), ("schnell_torch", "head", "diffusers", SCH, [S0, S1])]}[a.plan]


def show_engine_lines(be):
    """The engine's own line about the LoRA goes into the server log (measuring only)."""
    f = be / "core/inference/sd_cpp_server.py"; s = f.read_text(encoding = "utf-8"); mark = "                self._tail.append(line)\n"
    if "R34Y_ENGINE" not in s: assert s.count(mark) == 1; f.write_text(s.replace(mark, mark + '                if "lora" in line.lower() or "[W]" in line or "[E]" in line or "nan" in line.lower():\n                    print("R34Y_ENGINE", line[:300], flush = True)\n'), encoding = "utf-8")


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(arm, tree, engine, model, shots):
    from PIL import Image
    from studio_client import StudioClient
    x = {"tree": arm, "shots": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = os.environ.get("R33_HUB") or hubpin.start(), PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R33_PYDEPS")])]), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); lines = lambda: lp.read_text(encoding = "utf-8", errors = "replace").splitlines()
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        for i in range(3):
            t = time.time()
            try: c.images_load(timeout = 3000, poll = 0.5, engine = engine, **model); break
            except Exception as ex:
                print("load failed", str(getattr(ex, "detail", ex))[:600], flush = True)
                if i == 2 or srv.poll() is not None: raise
                time.sleep(60)
        q = c.images_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: q.get(k) for k in ("engine", "family", "gguf_filename", "supports_lora")}; print(arm, "LOAD", x["load_s"], json.dumps(x["status"]), flush = True); save()
        for name, prompt, seed, steps, guidance, lora, *more in shots:
            if (time.time() - T0) / 60 > a.lim: x["cut"] = name; print("CUT", name, flush = True); break
            k = {"name": name, "lora": lora}; x["shots"].append(k); n = len(lines()); t = time.time(); weight = more[0] if more else 1.0; px = int(os.environ.get("R33_PX") or (more[1] if len(more) > 1 else 1024))
            try:
                g = c.images_generate(prompt, timeout = 3000, width = px, height = px, steps = steps, guidance = guidance, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **({"loras": [{"id": lora, "weight": weight}]} if lora else {}), **({"init_image": base64.b64encode((H / "door.png").read_bytes()).decode(), "workflow": "edit"} if name.startswith("kontext") else {}))["images"][0]
                k["s"] = round(time.time() - t, 1); d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); k.update(size = im.size, recorded = g.get("loras"), px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); (O / f"{name}_{arm.rsplit('_', 1)[1]}.png").write_bytes(d)
            except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
            time.sleep(0.5); k["engine_lines"] = [l[12:312] for l in lines()[n:] if l.startswith("R34Y_ENGINE")][-6:]; print(arm, json.dumps(k), flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lines() if "assword" not in l and pw not in l]; (O / f"server_{arm}.log").write_text("\n".join(l[:600] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["trees"] = {k: v.exists() for k, v in TREE.items()}; print(json.dumps(r), flush = True)
    for be in TREE.values(): show_engine_lines(be)
    for arm in PLAN:
        if arm[0] in (os.environ.get("R33_ONLY") or arm[0]).split(","): serve(*arm)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
