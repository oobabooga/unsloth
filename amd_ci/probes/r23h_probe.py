#!/usr/bin/env python3
"""Radeon 8060S over Studio's HTTP routes, everything on Auto.
C  start checks after an update of the quant tables: main (B) against the change (H), own Studio home per side, a comment line added between two starts, Z-Image load times and log lines.
S  /api/system on both sides.  V  MiniMax-H3 video 864x480, 124 frames: INT8 (20 steps) and GGUF (3 steps).  W  the same INT8 load with 20 GiB of the pool taken by another program.
P  MiniMax-H3-Image 2048 px: INT8 and GGUF, two pictures each."""
import argparse, hashlib, io, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; H = H / "r23h" if (H / "r23h").is_dir() else H; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "C,V8,W8,P8,PG,VG")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R23H_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R23H_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r23h"; tmp.mkdir(parents = True, exist_ok = True); pw = "r23h-" + secrets.token_hex(8); seen_home = set()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "PYTHONDONTWRITEBYTECODE"}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
disk = lambda: round(shutil.disk_usage(tmp).free / 1e9, 1)
FOX = "a red fox walks through fresh snow in a pine forest, soft morning light"
PIC = ["A red bicycle leaning against a stone wall covered in ivy, a basket with bread and flowers, morning light.", "A small harbor with three wooden boats and a lighthouse on a hill, seagulls in the sky."]
KEEP = re.compile(r"probe|from the probe cache|stored verdict|h3_placement|\.loaded|out of memory|OutOfMemory|load_failed|sd_cpp|sd\.cpp|offload|int8_attention|Traceback|engine:", re.I)
err = lambda e: str(getattr(e, "detail", e))[:900]


def clip(c, x, name, frames = 124, steps = 20):
    t = time.time(); k = {"name": name, "steps": steps, "marks": []}; x["clips"] = x.get("clips", []) + [k]; last = None
    c.video_generate(FOX, width = 864, height = 480, num_frames = frames, steps = steps, seed = 1)
    while True:
        q = c.video_generate_progress(timeout = 120); now = time.time() - t; m = (q.get("phase"), q.get("step"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.2)
    k["s"] = round(time.time() - t, 2); save()
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    out.with_name(f"{x['arm']}_{name}.mp4").write_bytes(c.video_file(q["video"]["id"])); print(x["arm"], json.dumps(k), flush = True); save()


def load(c, x, kind, model, **kw):
    t = time.time(); st = getattr(c, kind + "_load")(model, timeout = 5400, poll = 0.1, **kw) or {}; dt = time.time() - t
    if kind == "images": st = c.images_status()
    x["load"] = {"s": round(dt, 2), "disk_free_gb": disk(), **{k: st.get(k) for k in ("engine", "device", "gguf_filename", "transformer_quant", "offload_policy", "attention_backend", "speed_optims", "resolved")}}
    print(x["arm"], json.dumps(x["load"])[:900], flush = True); save()


def pics(c, x):
    from PIL import Image
    for i, q in enumerate(PIC):
        t = time.time(); res = c.images_generate(q, width = 2048, height = 2048, seed = 42, enhance_prompt = False, timeout = 3000); d = c.images_file(res["images"][0]["id"])
        im = Image.open(io.BytesIO(d)).convert("RGB"); im.resize((1024, 1024)).save(out.with_name(f"{x['arm']}_{i}.jpg"), quality = 92)
        x["pics"] = x.get("pics", []) + [{"s": round(time.time() - t, 2), "px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size, "steps": (res["images"][0].get("settings") or res["images"][0]).get("steps")}]; print(x["arm"], x["pics"][-1], flush = True); save()


def system(c, x):
    for _ in range(90):   # the GPU answer arrives once the server has warmed up
        s = c.get("/api/system"); g = s.get("gpu") or {}
        if g.get("devices"): break
        time.sleep(1)
    time.sleep(5); s = c.get("/api/system"); x["system"] = {"memory": s.get("memory"), "gpu": s.get("gpu"), **{k: s[k] for k in s if re.search("tier|stream|quant", k)}}
    for n, f in (("video", lambda: c.video_download_plan("MiniMaxAI/MiniMax-H3")), ("video_gguf", lambda: c.video_download_plan("unsloth/MiniMax-H3-GGUF", model_kind = "gguf", gguf_filename = "minimax_h3_fl2va_pruned-Q4_K.gguf")), ("image", lambda: c.images_download_plan("MiniMaxAI/MiniMax-H3-Image")), ("image_gguf", lambda: c.images_download_plan("unsloth/MiniMax-H3-Image-GGUF", model_kind = "gguf", gguf_filename = "minimax_h3_image_pruned-Q4_K_M.gguf"))):
        try: x["system"]["plan_" + n] = f()
        except Exception as e: x["system"]["plan_" + n] = err(e)
    print(x["arm"], "SYSTEM", json.dumps(x["system"])[:3000], flush = True); save()


def stop(srv):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, home, body, hold = 0):
    from studio_client import StudioClient
    if (time.time() - T0) / 60 > LIM: r["runs"].append({"arm": arm, "error": "time limit"}); save(); return
    x = {"arm": arm, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": disk()}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; home = tmp / home; home.mkdir(exist_ok = True); srv = ball = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), UNSLOTH_STUDIO_HOME = str(home), **({} if home in seen_home else {"UNSLOTH_STUDIO_PASSWORD": pw})); seen_home.add(home)
    try:
        if hold:
            code = f"import torch, time; t = [torch.ones(2**28, device = 'cuda') for _ in range({hold})]; torch.cuda.synchronize(); print('held', [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()], flush = True); time.sleep(7200)"
            ball = subprocess.Popen([sys.executable, "-c", code], stdout = subprocess.PIPE, text = True, env = env, start_new_session = True); x["held"] = ball.stdout.readline().strip(); print(arm, x["held"], flush = True)
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); body(c, x)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1)
        for q in (srv, ball):
            if q: stop(q)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["events"] = [l[:460] for l in L if KEEP.search(l)][:60]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)


def drop(pat):
    """Room on the disk: weights no later part reads."""
    if disk() > 70: return
    for d in (tmp / "hf/hub").glob(pat): shutil.rmtree(d, ignore_errors = True); print("dropped", d.name, disk(), flush = True)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; r["disk_free_gb"] = disk(); print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"; inf = "core/inference/"
        r["trees"] = {k: ["quant_sources" in (d / inf / "diffusion_probe_cache.py").read_text(encoding = "utf-8"), "shared_memory_fit_tiers" in (d / inf / "media_fit_rows.py").read_text(encoding = "utf-8")] for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": [False, False], "head": [True, True]}, r["trees"]
        Z = lambda c, x: load(c, x, "images", "Tongyi-MAI/Z-Image-Turbo")
        def zpic(c, x):
            Z(c, x); t = time.time(); d = c.images_file(c.images_generate(PIC[0], width = 1024, height = 1024, steps = 8, guidance = 0.0, seed = 42, timeout = 2400)["images"][0]["id"])
            from PIL import Image
            x["pic"] = {"s": round(time.time() - t, 2), "px": hashlib.sha256(Image.open(io.BytesIO(d)).convert("RGB").tobytes()).hexdigest()[:16]}; save()
        def first(c, x): Z(c, x); system(c, x)
        def edit(name):
            for d in (base, head):
                with open(d / inf / name, "a", encoding = "utf-8") as f: f.write(f"\n# an update {time.time()}\n")
        GV, GI = {"model_kind": "gguf", "gguf_filename": "minimax_h3_fl2va_pruned-Q4_K.gguf"}, {"model_kind": "gguf", "gguf_filename": "minimax_h3_image_pruned-Q4_K_M.gguf"}
        for part in a.order.split(","):
            if part == "C":
                serve("B0", base, "hB", first); serve("H0", head, "hH", first); serve("Bsame", base, "hB", Z); serve("Hsame", head, "hH", Z)
                for n, order in ((1, "HB"), (2, "BH"), (3, "HB")):
                    edit("diffusion_transformer_quant.py")
                    for s in order: serve(f"{s}edit{n}", {"B": base, "H": head}[s], "h" + s, zpic if n == 3 else Z)
                edit("diffusion_native_w8a8_rdna.py"); serve("Hkernel", head, "hH", zpic); drop("models--*Z-Image*")
            if part == "V8": serve("V8", base, "hB", lambda c, x: (load(c, x, "video", "MiniMaxAI/MiniMax-H3"), clip(c, x, "int8")))
            if part == "W8": serve("W8", base, "hB", lambda c, x: (load(c, x, "video", "MiniMaxAI/MiniMax-H3"), clip(c, x, "held", steps = 4)), hold = 20)
            if part == "P8": drop("models--unsloth--MiniMax-H3"); serve("P8", base, "hB", lambda c, x: (load(c, x, "images", "MiniMaxAI/MiniMax-H3-Image"), pics(c, x)))
            if part == "PG": serve("PG", base, "hB", lambda c, x: (load(c, x, "images", "unsloth/MiniMax-H3-Image-GGUF", **GI), pics(c, x)))
            if part == "VG": drop("models--*H3-Image*"); drop("models--unsloth--MiniMax-H3-FP8"); serve("VG", base, "hB", lambda c, x: (load(c, x, "video", "unsloth/MiniMax-H3-GGUF", **GV), clip(c, x, "gguf", steps = 3)))
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
