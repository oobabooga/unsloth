#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: published LoRAs on the native engine, main against the change, and the same file on PyTorch. --plan a (FLUX.2 klein 4B, Z-Image) or b (Qwen-Image-2.1)."""
import argparse, hashlib, io, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r33z"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r33z"; tmp.mkdir(parents = True, exist_ok = True); pw = "r33z-" + secrets.token_hex(8); O = out.parent / "r33z"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
WEAK = 1 / 16  # the file stores alpha 128, rank 64 with rsLoRA: strength 16
PIX = "pixel art sprite, a small stone castle on a green hill with a red flag, game asset"; FOX = "A red fox sitting in fresh snow in front of a wooden cabin at dusk, warm light in the window, photo"; MUG = "A blue ceramic mug on a wooden table next to a small sign that says OPEN, morning light, photo"
LIM = "Limbicnation/pixel-art-lora:pytorch_lora_weights"; FUN = "alibaba-pai/Z-Image-Fun-Lora-Distill:Z-Image-Fun-Lora-Distill-4-Steps-2602"; COM = "Com" + "fy-Org/Qwen-Image-2.1:loras/p_q_image_2.1_"
KLEIN = dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"); ZIMG = dict(model_path = "unsloth/Z-Image-GGUF", gguf_filename = "z-image-Q4_K_M.gguf"); QWEN = dict(model_path = "unsloth/Qwen-Image-2.1-GGUF", gguf_filename = os.environ.get("R33_QWEN") or "qwen-image-2.1-Q4_K_M.gguf")
# shot: (name, prompt, seed, steps, guidance, LoRA or None)
K0 = ("klein_plain", PIX, 7, 4, 1.0, None); K1 = ("klein_pixel", PIX, 7, 4, 1.0, LIM + ".safetensors"); K2 = ("klein_pixel_other_names", PIX, 7, 4, 1.0, LIM + ".com" + "fyui.safetensors"); K3 = ("klein_sprint", FOX, 8, 2, 1.0, "radames/FLUX.2-klein-Sana-Sprint"); K4 = ("klein_sprint_plain", FOX, 8, 2, 1.0, None)
Z0 = ("zimage_plain", FOX, 9, 4, 1.0, None); Z1 = ("zimage_fast", FOX, 9, 4, 1.0, FUN + ".safetensors"); Z2 = ("zimage_fast_other_names", FOX, 9, 4, 1.0, FUN + "-Com" + "fyUI.safetensors")
Q0 = ("qwen21_plain", MUG, 5, 6, 1.0, None); Q1 = ("qwen21_6steps", MUG, 5, 6, 1.0, COM + "6_steps_v0.2_com" + "fyui_bf16.safetensors"); Q2 = ("qwen21_5steps", MUG, 5, 5, 1.0, COM + "5_steps_v0.1_com" + "fyui_bf16.safetensors")
W1 = ("klein_worked", PIX, 7, 4, 1.0, "adirik/pixel-art-lora-flux.2-klein-4B:pixelart_lora.safetensors"); K5 = ("klein_pixel_weak", PIX, 7, 4, 1.0, LIM + ".safetensors", WEAK)
TURBO = dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf"); T0_ = ("turbo_plain", FOX, 9, 8, 1.0, None); T1 = ("turbo_fun", FOX, 9, 8, 1.0, FUN + ".safetensors"); T2 = ("turbo_fun_other_names", FOX, 9, 8, 1.0, FUN + "-Com" + "fyUI.safetensors")
B1 = ("base_plain_small", FOX, 9, 4, 1.0, None, 1.0, 512); B2 = ("base_plain_small_cfg", FOX, 9, 20, 4.0, None, 1.0, 512); B3 = ("base_plain_mug", MUG, 5, 4, 1.0, None)
PLAN = {"c": [("turbo_main", "base", "sd_cpp", TURBO, [T0_, T1, T2]), ("turbo_change", "head", "sd_cpp", TURBO, [T1, T2]), ("base_main", "base", "sd_cpp", ZIMG, [B1, B2, B3]), ("klein_main", "base", "sd_cpp", KLEIN, [W1, K5]), ("klein_change", "head", "sd_cpp", KLEIN, [W1, K5, K2]), ("klein_torch", "head", "diffusers", KLEIN, [W1, K5, K2]), ("turbo_torch", "head", "diffusers", TURBO, [T2]), ("base_torch", "head", "diffusers", ZIMG, [Z0, Z2])],
        "a": [("klein_main", "base", "sd_cpp", KLEIN, [K0, K1, K2, K4, K3]), ("klein_change", "head", "sd_cpp", KLEIN, [K1, K2, K3]), ("zimage_main", "base", "sd_cpp", ZIMG, [Z0, Z1, Z2]), ("zimage_change", "head", "sd_cpp", ZIMG, [Z1, Z2]), ("klein_torch", "head", "diffusers", KLEIN, [K1, K3]), ("zimage_torch", "head", "diffusers", ZIMG, [Z1])],
        "b": [("qwen21_main", "base", "sd_cpp", QWEN, [Q0, Q1, Q2]), ("qwen21_change", "head", "sd_cpp", QWEN, [Q1, Q2]), ("qwen21_torch", "head", "diffusers", QWEN, [Q1])]}[a.plan]


def show_engine_lines(be):
    """The engine's own line about the LoRA goes into the server log (measuring only)."""
    f = be / "core/inference/sd_cpp_server.py"; s = f.read_text(encoding = "utf-8"); mark = "                self._tail.append(line)\n"
    if "R33Z_ENGINE" not in s: assert s.count(mark) == 1; f.write_text(s.replace(mark, mark + '                if "lora" in line.lower() or "[W]" in line or "[E]" in line or "nan" in line.lower():\n                    print("R33Z_ENGINE", line[:300], flush = True)\n'), encoding = "utf-8")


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
                g = c.images_generate(prompt, timeout = 3000, width = px, height = px, steps = steps, guidance = guidance, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **({"loras": [{"id": lora, "weight": weight}]} if lora else {}))["images"][0]
                k["s"] = round(time.time() - t, 1); d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); k.update(size = im.size, recorded = g.get("loras"), px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); (O / f"{name}_{arm.rsplit('_', 1)[1]}.png").write_bytes(d)
            except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
            time.sleep(0.5); k["engine_lines"] = [l[12:312] for l in lines()[n:] if l.startswith("R33Z_ENGINE")][-6:]; print(arm, json.dumps(k), flush = True); save()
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
