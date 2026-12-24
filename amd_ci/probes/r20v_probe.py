#!/usr/bin/env python3
"""What a second and third input picture costs in GPU memory, over Studio's HTTP routes, everything on Auto. Arms: PIC (makes the three input pictures with Qwen-Image-2.1), Q21 (the same model edits 1 to 3 of them),
E (Qwen-Image-Edit 2511 Q4_K_M), I8 / BF (the same model from the 16-bit files, INT8 / as it is), M8 P8 M16 P16 M0 P0 (0 = the card as it is; main / change with the GPU presented as an 8 or 16 GB card and torch limited to that)."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r20v"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "PIC,E"); p.add_argument("--marker", default = "diffusion_families.py=condition_pixel_weight = 0.19,")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R20V_LIMIT_MIN", "135")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R20V_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r20v"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r20v-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R20V_CFG") or "{}")  # a tiny local model for a dry run
E2 = CFG.get("edit") or dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q4_K_M.gguf")
FULL = CFG.get("edit") or dict(model_path = "Qwen/Qwen-Image-Edit-2511")
Q21 = dict(model_path = "unsloth/Qwen-Image-2.1-GGUF", gguf_filename = CFG.get("q21", "qwen-image-2.1-Q4_K_M.gguf"))
SIDE, STEPS = CFG.get("side", 1024), CFG.get("steps", 4)
PICS = ["A small brown teddy bear with a red scarf, standing, full body, plain light grey background, studio photo.", "A blue ceramic cup with white dots on a plain white background, product photo.", "A cozy living room with a green sofa, a wooden table and a tall window, evening light, photo."]
ASK = "The teddy bear from image 1 sits on the green sofa in the room of image 3 and holds the blue cup from image 2."
KEEP = re.compile(r"diffusion\.(loaded|transformer_quant|load_failed|memory|speed|offload|generate|plan|cfg)|r20v meter|out of memory|OutOfMemory|Traceback|streaming|resident", re.I)


def step(x, name, call):
    """One named step: the error of a refused request is a result here, not the end of the run."""
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; n = len(meter(x))
    try: v.update(call() or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:900]
    v["s"] = round(time.time() - t, 1); rows = meter(x)[n:]
    if rows: v["meter"] = rows
    print(x["arm"], name, json.dumps(v)[:1500], flush = True); save()


def meter(x): f = Path(x["meter_file"]); return [json.loads(l) for l in f.read_text(encoding = "utf-8").splitlines()] if f.exists() else []
def load(c, m, **kw):
    c.images_load(**m, timeout = 5400, poll = 0.5, **kw); s = c.images_status()
    return {k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "attention_backend", "generation_defaults")}


def pic(c, x, name, prompt, n = 0, size = None, keep = None, **kw):
    from PIL import Image
    f = dict(width = SIDE, height = SIDE, steps = STEPS, seed = 42); f.update(kw)
    if n:
        def src(i):
            im = Image.open(out.with_name(f"input_{i + 1}.png")).convert("RGB"); im = im.resize((size, size), Image.LANCZOS) if size else im
            b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        f.update(workflow = "edit", init_image = src(0), reference_images = [src(i) for i in range(1, n)] or None)
    d = c.images_file(c.images_generate(prompt, timeout = 3000, **f)["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); (out.with_name(keep) if keep else out.with_name(f"{x['arm']}_{name}.png")).write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def dry_pictures():
    from PIL import Image
    for i, col in enumerate(((190, 60, 40), (40, 90, 200), (60, 160, 80))): Image.linear_gradient("L").resize((SIDE, SIDE)).convert("RGB").point(lambda v: v).save(out.with_name(f"input_{i + 1}.png")) if i else Image.new("RGB", (SIDE, SIDE), col).save(out.with_name("input_1.png"))


def make(c, x):
    if CFG: return dry_pictures()
    step(x, "load", lambda: load(c, Q21))
    for i, t in enumerate(PICS): step(x, f"input_{i + 1}", lambda i = i, t = t: pic(c, x, "", t, keep = f"input_{i + 1}.png", steps = 12, guidance = 1.0, width = 1024, height = 1024))
    if not all(out.with_name(f"input_{i}.png").exists() for i in (1, 2, 3)): x["note"] = "drawn stand-in pictures"; dry_pictures()


def q21(c, x):
    step(x, "load", lambda: load(c, Q21)); step(x, "text", lambda: pic(c, x, "text", PICS[0], guidance = 1.0, width = 2048, height = 2048))
    for n in (1, 2, 3, 1): step(x, f"ref1024_{n}" + ("_again" if f"ref1024_{n}" in x["steps"] else ""), lambda n = n: pic(c, x, f"ref1024_{n}", ASK, n, guidance = 1.0, width = 2048, height = 2048, reference_resolution = 1024))
    for n in (1, 2): step(x, f"page_{n}", lambda n = n: pic(c, x, f"page_{n}", ASK, n, guidance = 1.0, width = 2048, height = 2048))


def edit(c, x, m = E2, short = False, **kw):
    step(x, "load", lambda: load(c, m, **kw)); P = lambda name, n, **k: step(x, name, lambda: pic(c, x, name, ASK, n, **{"guidance": 4.0, **k}))
    for n in (1, 2, 3): P(f"two_branch_{n}", n)
    for n in (1, 2, 3): P(f"one_branch_{n}", n, guidance = 1.0)
    P("two_branch_1_again", 1); P("two_branch_3_again", 3)
    if not short: P("two_mp_1", 1, size = 1448); P("two_mp_3", 3, size = 1448)


def card(c, x):
    mode = {"memory_mode": "low_vram"} if x["arm"][0] == "L" else {}; step(x, "load", lambda: load(c, E2, **mode)); P = lambda name, n, **k: step(x, name, lambda: pic(c, x, name, ASK, n, **{"guidance": 4.0, "steps": CFG.get("steps", 8), **k}))
    if "error" in x["steps"]["load"]: step(x, "load_again", lambda: load(c, E2, **mode))
    P("one", 1); P("two", 2); P("three", 3); P("one_again", 1)
    if x["arm"][0] == "M": P("three_anyway", 3, allow_oversized = True)


def after_oom(c, x):
    """An edit that runs out of memory, then a smaller one with other words (so the text encoder runs again)."""
    step(x, "load", lambda: load(c, E2)); P = lambda name, n, **k: step(x, name, lambda: pic(c, x, name, k.pop("ask", ASK), n, **{"guidance": 4.0, "steps": 4, **k}))
    P("one", 1); P("three_anyway", 3, allow_oversized = True); P("next", 1, ask = "Make the scarf of the teddy bear green."); P("next_again", 1, ask = "Make the scarf of the teddy bear yellow.")


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, body, gb = 0, **kw):
    from studio_client import StudioClient
    x = {"arm": arm, "card_gb": gb, "steps": {}, "at_min": round((time.time() - T0) / 60, 1), "meter_file": str(out.with_name(f"meter_{arm}.jsonl"))}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R20V_PYDEPS")])]), R20V_METER = x["meter_file"], R20V_CARD_GB = str(gb), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(float(os.environ.get("R20V_SETTLE", "8"))); body(c, x, **kw)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:500] for l in L if KEEP.search(l)][:220]
        if x.get("error") or not meter(x): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k not in ("events", "steps")})[:2000], flush = True); time.sleep(4)


ARMS = {"PIC": ("head", make, {}), "Q21": ("head", q21, {}), "E": ("head", edit, {}), "I8": ("head", edit, {"m": FULL, "short": True, "transformer_quant": "int8"}), "BF": ("head", edit, {"m": FULL, "short": True, "transformer_quant": "none"}),
        "M8": ("base", card, {"gb": 8}), "P8": ("head", card, {"gb": 8}), "M16": ("base", card, {"gb": 16}), "P16": ("head", card, {"gb": 16}), "P12": ("head", card, {"gb": 12}), "M12": ("base", card, {"gb": 12}), "L12": ("head", card, {"gb": 12}), "XM": ("base", after_oom, {"gb": 12}), "XP": ("head", after_oom, {"gb": 12}), "M0": ("base", card, {}), "P0": ("head", card, {})}
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory >> 20 if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        mf, mt = a.marker.split("=", 1); r["trees"] = {k: mt in (d / "core/inference" / mf).read_text(encoding = "utf-8") for k, d in trees.items()}
        for arm in a.arms.split(","): t, body, kw = ARMS[arm]; serve(arm, trees[t], body, **kw)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
