#!/usr/bin/env python3
"""Picture edits on the processor through Studio's own server: seconds, memory and the pictures at several output sizes."""
import argparse, base64, io, json, math, os, re, secrets, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r38y_edit"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--model", required = True); p.add_argument("--cells", required = True, help = "PHOTO:SIDE,..."); p.add_argument("--cap-min", type = float, default = 40)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "model": a.model, "cells": {}}
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r38y_edit"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r38y-" + secrets.token_hex(8)
VAE3 = ("unsloth/flux-3-image-klein-FP8", ["vae/*"]); VL8 = ("unsloth/Qwen3-VL-8B-Instruct-GGUF", ["Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", "mmproj-F16.gguf"])
MODELS = {  # repo, file, torch, files to fetch ahead
    "flux3": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", False, [VAE3, ("unsloth/Qwen3-VL-4B-Instruct-GGUF", ["Qwen3-VL-4B-Instruct-Q8_0.gguf"])]),
    "qwen21t": ("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf", False, [VL8]),
    "qwen21": ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf", False, [VL8]),
    "h3image": ("unsloth/MiniMax-H3-Image-GGUF", "minimax_h3_image_pruned-Q4_K_M.gguf", False, [("unsloth/MiniMax-H3-GGUF", ["qwen3vl_32b_minimax_h3-Q4_K_M.gguf"]), ("MiniMaxAI/MiniMax-H3-Image", ["vae/*"])]),
    "klein4b": ("black-forest-labs/FLUX.2-klein-4B", None, True, [("black-forest-labs/FLUX.2-klein-4B", ["*.json", "transformer/*", "text_encoder/*", "tokenizer/*", "vae/*", "scheduler/*"])])}
ASK = {"cat": "Put a red knitted scarf around the cat's neck.", "float": "Change the letters so that the pool floats spell SWIM.", "cloud": "Replace the yellow armchair with a green sofa.", "balloon": "Make the balloon blue and white instead of red and white.", "fox": "Turn the photo into a watercolor painting.", "frog": "Change the chef's hat into a yellow straw hat.", "turtle": "Add three small yellow fish in front of the turtle.", "cake": "Put one lit candle on top of the big cake.", "poppy": "Make the flower purple.", "watermelon": "Change the yellow background to light blue."}
repo, gguf, torch_, more = MODELS[a.model]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_SD_CPP_PATH = str(tmp / "sdcpu"),
    CUDA_VISIBLE_DEVICES = "", HIP_VISIBLE_DEVICES = "-1", ROCR_VISIBLE_DEVICES = "-1", VK_DRIVER_FILES = "/nonexistent", VK_ICD_FILENAMES = "/nonexistent")
G = 1 << 30


def watch(pid):
    import psutil
    while True:
        try:
            me = psutil.Process(pid); live = [me, *me.children(recursive = True)]; r["mem_free_low_gib"] = min(r.get("mem_free_low_gib", 1e9), round(psutil.virtual_memory().available / G, 1))
            for q in live:
                n = q.name().lower()
                if not (n.startswith("sd-") or (torch_ and q.pid == pid)): continue
                own = next(int(l.split()[1]) * 1024 for l in open(f"/proc/{q.pid}/status") if l.startswith("RssAnon")); rss = q.memory_info().rss; cell = r.setdefault("memory", {}).setdefault(r.get("now", "load"), {})
                for k, v in (("own", own), ("rss", rss)): cell[k] = max(cell.get(k, 0), round(v / G, 2))
                r["argv"] = [Path(x).name if os.sep in x else x for x in q.cmdline()][:60]
        except Exception as e: r["watch_error"] = repr(e)[:200]
        time.sleep(1)


def main():
    from PIL import Image
    if a.state == "base": r["skipped"] = True; return
    be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; ex = be.parent / "frontend/src/features/images/examples"
    r["cpu"] = subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)|Core'; free -g | head -2", shell = True, capture_output = True, text = True).stdout
    if not torch_:
        q = subprocess.run([sys.executable, str(be.parent / "install_sd_cpp_prebuilt.py"), "--accelerator", "cpu", "--install-dir", str(tmp / "sdcpu")], env = env, capture_output = True, text = True); r["engine_install"] = [q.returncode, (q.stdout + q.stderr)[-500:]]
    for rp, files in ([(repo, [gguf])] if gguf else []) + more:
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", rp, "--allow", *files, "--limit-min", "30"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True)
        r.setdefault("fetch", []).append([rp, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-400:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()
    from studio_client import StudioClient
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    lp = tmp / "server.log"
    path = [str(be)] if torch_ else [str(H / "notorch"), str(be)]
    srv = subprocess.Popen([sys.executable, str(H / "light_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = os.pathsep.join(path), UNSLOTH_STUDIO_PASSWORD = pw), stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 6000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); threading.Thread(target = watch, args = (srv.pid,), daemon = True).start(); t = time.time()
        for i in range(3):
            try: c.images_load(repo, timeout = 2400, **({"gguf_filename": gguf, "model_kind": "gguf"} if gguf else {"model_kind": "pipeline"})); r.pop("load_error", None); break
            except Exception as e: r["load_error"] = str(getattr(e, "detail", e))[:800]; print("load", r["load_error"], flush = True); save(); time.sleep(45)
        r["load_s"] = round(time.time() - t, 1); s = c.images_status(); r["status"] = {k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "family", "gguf_variant", "native_mode", "workflows", "default_size", "conditioning")}; print(json.dumps(r["status"]), flush = True); save()
        for cell in a.cells.split(","):
            if (time.time() - T0) / 60 > a.cap_min: r["cells"][cell] = {"left_out": "no time"}; continue
            name, side = cell.split(":"); im = Image.open(ex / f"{name}.webp").convert("RGB"); b = io.BytesIO(); im.save(b, "PNG"); r["now"] = cell; x = r["cells"][cell] = {}
            size = {}
            if side != "none":
                m = 32; k = math.sqrt(int(side) ** 2 / (im.width * im.height)); size = {"width": round(im.width * k / m) * m, "height": round(im.height * k / m) * m}
            t = time.time()
            try:
                o = c.images_generate(ASK[name], timeout = 5400, workflow = "reference", init_image = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), seed = 42, enhance_prompt = False, **size); g = o["images"][0]
                x.update(s = round(time.time() - t, 1), size = [g.get("width"), g.get("height")], steps = g.get("steps"), guidance = g.get("guidance"), run_s = g.get("generation_seconds")); Image.open(io.BytesIO(c.images_file(g["id"]))).convert("RGB").save(out.with_name(f"{a.model}_{name}_{side}.webp"), quality = 92); x["done"] = True
            except Exception as e: x["error"] = str(getattr(e, "detail", e))[:600]; x["s"] = round(time.time() - t, 1)
            print(cell, json.dumps(x), json.dumps((r.get("memory") or {}).get(cell)), flush = True); save()
    finally:
        srv.kill(); srv.wait(60)
        L = [l[:700] for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if pw not in l and "assword" not in l]
        r["events"] = [l for l in L if re.search(r"LIGHT|sd-server|backend|s/it|completed|taking|buffer size|processor|Error|error", l) and "request_completed" not in l][-120:]; r["log_tail"] = L[-40:]; save()


try: main()
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
