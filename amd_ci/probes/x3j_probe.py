#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: edits of very wide photos with FLUX.3 klein, main against the change."""
import argparse, base64, hashlib, io, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "x3j"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "x3j"; tmp.mkdir(parents = True, exist_ok = True); pw = "x3j-" + secrets.token_hex(8); O = out.parent / "x3j"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
KLEIN = dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf")
SHOTS = [("screen", (1456, 400), "Change the red circle at the lower left to a blue star. Keep everything else unchanged."), ("wide", (1952, 544), "Make the lighthouse red. Keep everything else unchanged."), ("photo", (1184, 880), "Make the lighthouse red. Keep everything else unchanged.")]
PLAN = [(f"{e}_{side}", tree, e) for e in a.plan.split(",") for side, tree in (("main", "base"), ("change", "head"))]


def screen():
    """A 3840 x 1080 screenshot of two monitors: thin lines, text and flat areas show the smallest shift."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (3840, 1080), (238, 240, 244)); d = ImageDraw.Draw(im); font = lambda n: ImageFont.load_default(n)
    for x0 in (0, 1920):
        d.rectangle((x0 + 60, 60, x0 + 1860, 1020), fill = "white", outline = (60, 60, 60), width = 4); d.rectangle((x0 + 60, 60, x0 + 1860, 130), fill = (52, 73, 110)); d.text((x0 + 90, 72), ("Travel plan" if x0 else "Monthly report"), fill = "white", font = font(44))
    for i in range(13): d.line((900, 220 + i * 60, 1800, 220 + i * 60), fill = (90, 90, 90), width = 3)
    for i in range(16): d.line((900 + i * 60, 220, 900 + i * 60, 940), fill = (90, 90, 90), width = 3)
    for i, h in enumerate((120, 260, 180, 420, 330, 520, 610)): d.rectangle((910 + i * 120, 940 - h, 980 + i * 120, 940), fill = (70, 140, 90))
    for i, t in enumerate(("Income 48,200", "Rent 12,000", "Travel 3,450", "Food 6,120", "Books 840")): d.text((130, 200 + i * 90), t, fill = (30, 30, 30), font = font(52))
    d.ellipse((160, 760, 360, 960), fill = (210, 40, 40)); d.text((2060, 200), "Monday: harbour walk", fill = (30, 30, 30), font = font(60)); d.text((2060, 300), "Tuesday: old town", fill = (30, 30, 30), font = font(60)); d.text((2060, 400), "Wednesday: train home", fill = (30, 30, 30), font = font(60))
    for i in range(10): d.rectangle((2060 + i * 160, 620, 2180 + i * 160, 900), outline = (40, 40, 160), width = 5)
    return im


def fitted(im, size):
    from PIL import Image, ImageOps
    return ImageOps.fit(im, size, Image.LANCZOS)


def show_engine_lines(be):
    """The engine's own line about the LoRA goes into the server log (measuring only)."""
    f = be / "core/inference/sd_cpp_server.py"; s = f.read_text(encoding = "utf-8"); mark = "                self._tail.append(line)\n"
    if "X3J_ENGINE" not in s: assert s.count(mark) == 1; f.write_text(s.replace(mark, mark + '                if "lora" in line.lower() or "[W]" in line or "[E]" in line or "nan" in line.lower():\n                    print("X3J_ENGINE", line[:300], flush = True)\n'), encoding = "utf-8")


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


SOURCES = {}
def serve(arm, tree, engine, model = KLEIN, shots = SHOTS):
    from PIL import Image
    from studio_client import API, StudioClient
    x = {"tree": arm, "shots": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; uh = tmp / f"user_{arm}"; uh.mkdir(parents = True, exist_ok = True); be = TREE[tree]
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
        q = c.images_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: q.get(k) for k in ("engine", "family", "gguf_filename", "transformer_quant", "generation_defaults")}; print(arm, "LOAD", x["load_s"], json.dumps(x["status"]), flush = True); save()
        def pic(name, k, **kw):
            t = time.time()
            try:
                g = c.images_generate(timeout = 3000, seed = 7, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **kw)["images"][0]
                k["s"] = round(time.time() - t, 1); im = Image.open(io.BytesIO(c.images_file(g["id"]))).convert("RGB"); k.update(size = im.size, px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); im.save(O / f"{name}.png"); return im
            except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
        if not SOURCES:
            SOURCES["screen"] = screen(); k = {"name": "source"}; x["shots"].append(k); big = pic("source", k, prompt = "A white lighthouse on a rocky headland, small harbour with fishing boats, stone houses, clear morning light, photo", width = 1952, height = 1472)
            big = big.resize((3904, 2944), Image.LANCZOS); SOURCES["photo"] = big.crop((0, 0, 3904, 2928)); SOURCES["wide"] = big.crop((128, 900, 128 + 3648, 1900))
            for n, im in SOURCES.items(): im.save(O / f"source_{n}.png")
        for name, size, prompt in shots:
            if (time.time() - T0) / 60 > a.lim: x["cut"] = name; print("CUT", name, flush = True); break
            k = {"name": name}; x["shots"].append(k); n = len(lines()); b = io.BytesIO(); SOURCES[name].save(b, "PNG")
            pic(f"{name}_{arm}", k, prompt = prompt, width = size[0], height = size[1], init_image = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), workflow = "edit")
            time.sleep(0.5); k["engine_lines"] = [l[12:312] for l in lines()[n:] if l.startswith("X3J_ENGINE")][-6:]; print(arm, json.dumps(k), flush = True); save()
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
def differences():
    """Mean difference to the photo at the size of the picture, and the shift that fits best, tile by tile without the edited place."""
    import numpy as np
    from PIL import Image
    r["differs"] = {}
    for x in r["runs"]:
        for k in x["shots"]:
            if k["name"] not in SOURCES or not k.get("size"): continue
            g = lambda im: np.asarray(im.convert("L")).astype(float)
            out, src = g(Image.open(O / f"{k['name']}_{x['tree']}.png")), g(fitted(SOURCES[k["name"]], tuple(k["size"]))); h, w = out.shape; T, M = 96, 24; rows = []
            for y in range(M, h - T - M + 1, T):
                for q in range(M, w - T - M + 1, T):
                    s = src[y:y + T, q:q + T]
                    if s.std() < 12: continue
                    e = {(dy, dx): float(abs(out[y + dy:y + dy + T, q + dx:q + dx + T] - s).mean()) for dy in range(-24, 25, 2) for dx in range(-24, 25, 2)}; at = min(e, key = lambda z: (round(e[z], 1), abs(z[0]) + abs(z[1]))); rows.append((abs(at[0]), abs(at[1]), e[(0, 0)], e[at]))
            m = np.array(rows); r["differs"][f"{k['name']} {x['tree']}"] = {"tiles": len(rows), "shift_down_px": round(float(np.median(m[:, 0])), 1), "shift_side_px": round(float(np.median(m[:, 1])), 1), "moved_tiles": int(((m[:, 0] >= 4) | (m[:, 1] >= 4)).sum()), "diff_at_place": round(float(np.median(m[:, 2])), 1), "diff_best": round(float(np.median(m[:, 3])), 1)}
    print("DIFFERS", json.dumps(r["differs"], indent = 1), flush = True)
try: differences()
except Exception as e: print("differences", repr(e)[:300])
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
