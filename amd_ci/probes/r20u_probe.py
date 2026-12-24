#!/usr/bin/env python3
"""ControlNet beside a GGUF or INT8 image model over Studio's HTTP routes, against the 16-bit model. QM = main (refuses), QG = Qwen-Image GGUF, Q16 = 16 bit, QI = INT8, FG / F16 = FLUX.1 dev."""
import argparse, base64, glob, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r20u"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R20U_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R20U_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r20u"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r20u-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R20U_CFG") or "{}")  # a tiny local model for a dry run
QW = CFG.get("qwen", {"load": {"model_path": "unsloth/Qwen-Image-2512-GGUF", "gguf_filename": "qwen-image-2512-Q4_K_M.gguf"}, "dense": {"model_path": "unsloth/Qwen-Image-2512", "model_kind": "pipeline"}, "cn": "qwen-union", "steps": 20, "guidance": 4.0})
OQ = CFG.get("orig", {"load": {"model_path": "unsloth/Qwen-Image-GGUF", "gguf_filename": "qwen-image-Q4_K_M.gguf"}, "dense": {"model_path": "unsloth/Qwen-Image", "model_kind": "pipeline"}, "cn": "qwen-union", "steps": 20, "guidance": 4.0})
FX = CFG.get("flux", {"load": {"model_path": "unsloth/FLUX.1-dev-GGUF", "gguf_filename": "flux1-dev-Q4_K_M.gguf"}, "dense": {"model_path": "unsloth/FLUX.1-dev", "model_kind": "pipeline"}, "cn": "flux-union-pro", "steps": 20, "guidance": 3.5})
SIDE, STEPS = CFG.get("side", 1024), 20
PROMPTS = {"a": "A stone cottage with a thatched roof beside a tall round tree, a wooden fence, green hills, warm evening sun, photo.", "b": "A cottage and a tree in deep snow at night, light in the windows, full moon, oil painting."}
KEEP = re.compile(r"diffusion\.(loaded|transformer_quant|lora|load_failed|memory|speed)|LoRA|lora_|out of memory|OutOfMemory|Traceback", re.I)


GPU = [f for d in glob.glob("/sys/class/drm/card*/device") if Path(d, "mem_info_vram_used").exists() for f in (d + "/mem_info_vram_used", d + "/mem_info_gtt_used")]
class Peak(threading.Thread):
    """Highest memory the card held and lowest free RAM while something runs."""
    def __init__(self): super().__init__(daemon = True); self.ram = 1 << 60; self.gpu = 0; self.on = True; self.start()
    def run(self):
        while self.on:
          if GPU: self.gpu = max(self.gpu, sum(int(Path(f).read_text()) for f in GPU))
          self.ram = min(self.ram, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024); time.sleep(0.2)
    def end(self): self.on = False; self.join(); return {"gpu_gb": round(self.gpu / 1e9, 2), "ram_free_gb": round(self.ram / 1e9, 1)}


def weights():
    """Weight files in the download cache: what a load really fetched."""
    hub = tmp / "hf/hub"; seen = {}
    for f in hub.glob("models--*/snapshots/*/**/*"):
        if f.suffix in (".safetensors", ".gguf", ".bin") and f.is_file(): seen["/".join([f.relative_to(hub).parts[0], *f.relative_to(hub).parts[3:]])] = round(f.stat().st_size / 1e9, 3)
    return seen


def err(e): return str(getattr(e, "detail", e))[:700]
def step(x, name, call):
    """One named step: the error of a refused load is a result here, not the end of the run."""
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return None
    pk = Peak(); t = time.time(); v = x["steps"][name] = {}
    try: v.update(call() or {}); ok = True
    except Exception as e: v["error"] = err(e); ok = False
    v["s"] = round(time.time() - t, 1); v.update(pk.end()); print(x["arm"], name, json.dumps(v)[:900], flush = True); save(); return ok


def load(c, m, loras = None, **kw):
    for n in range(3):
        try: c.images_load(**m, loras = loras, timeout = 3600, poll = 0.3, **kw); break
        except Exception as e:
            if n == 2 or "stalled" not in err(e): raise
    s = c.images_status()
    return {**{k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "offload_policy", "speed_mode", "supports_lora", "lora_unavailable_reason", "load_lora_specs", "baked_loras")}, "quant": (s.get("resolved") or {}).get("transformer_quant"), "speed": (s.get("resolved") or {}).get("speed_mode")}


def pic(c, x, name, key, loras = None, **kw):
    from PIL import Image
    f = dict(width = SIDE, height = SIDE, steps = STEPS, seed = 42); f.update(kw)
    res = c.images_generate(f.pop("prompt", None) or PROMPTS[key], loras = [{"id": i, "weight": w} for i, w in loras or []], timeout = 3000, **f)
    d = c.images_file(res["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{x['arm']}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def state(c): s = c.images_status(); return {"loaded": s.get("loaded"), "gguf": s.get("gguf_filename")}
def control_map():
    """A line drawing as an edge map: a cottage, a tree, a fence and a hill line, white on black."""
    from PIL import Image, ImageDraw
    n = 1024; im = Image.new("RGB", (n, n)); d = ImageDraw.Draw(im); w = dict(fill = "white", width = 5)
    d.arc((-300, 520, 1324, 1400), 180, 360, **w); d.rectangle((180, 470, 560, 760), outline = "white", width = 5); d.line([(140, 480), (370, 270), (600, 480)], **w); d.rectangle((330, 600, 420, 760), outline = "white", width = 5)
    for x in (215, 465): d.rectangle((x, 540, x + 70, 620), outline = "white", width = 5); d.line([(x + 35, 540), (x + 35, 620)], **w); d.line([(x, 580), (x + 70, 580)], **w)
    d.rectangle((470, 290, 520, 390), outline = "white", width = 5); d.line([(760, 780), (770, 520)], **w); d.line([(810, 780), (800, 520)], **w); d.ellipse((640, 220, 930, 540), outline = "white", width = 5); d.ellipse((90, 90, 220, 220), outline = "white", width = 5)
    for x in range(600, 1010, 60): d.line([(x, 800), (x, 900)], **w)
    d.line([(590, 830), (1010, 830)], **w); d.line([(590, 870), (1010, 870)], **w); return im


EX = {"url": "https://huggingface.co/InstantX/Qwen-Image-ControlNet-Union/resolve/main/conds/canny.png", "prompt": "Aesthetics art, traditional asian pagoda, elaborate golden accents, sky blue and white color palette, swirling cloud pattern, digital illustration, east asian architecture, ornamental rooftop, intricate detailing on building, cultural representation."}
def example(c, x, k, load_kw, names):
    """The ControlNet's own published edge picture and prompt, beside our line drawing."""
    import urllib.request
    from PIL import Image
    f = out.with_name("control_example.png")
    if not f.exists(): f.write_bytes(urllib.request.urlopen(EX["url"], timeout = 120).read())
    w, h = Image.open(f).size; w, h = w // 16 * 16, h // 16 * 16; m = io.BytesIO(); control_map().save(m, "PNG"); b64 = lambda d: "data:image/png;base64," + base64.b64encode(d).decode()
    ctl = lambda d: {"id": k["cn"], "image": b64(d), "control_type": "passthrough", "strength": 1.0}; g = dict(steps = k["steps"], guidance = k["guidance"]); S = lambda n, q: step(x, n, q)
    J = {"plain_a": lambda n: pic(c, x, n, "a", **g), "control_a": lambda n: pic(c, x, n, "a", controlnet = ctl(m.getvalue()), **g), "plain_e": lambda n: pic(c, x, n, "a", **{**g, "prompt": EX["prompt"], "width": w, "height": h}), "control_e": lambda n: pic(c, x, n, "a", controlnet = ctl(f.read_bytes()), **{**g, "prompt": EX["prompt"], "width": w, "height": h})}
    if S("load", lambda: load(c, k["load"] if not load_kw.get("dense") else k["dense"], **{a: b for a, b in load_kw.items() if a != "dense"})):
        for n in names: S(n, lambda: J[n](n))


def model(c, x, k, load_kw, controlled = ("a", "b"), extra = False):
    """One load: pictures without the control, with it, with strength 0; every step is timed."""
    f = io.BytesIO(); m = control_map(); m.save(out.with_name("control.png")); m.save(f, "PNG"); u = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()
    ctl = lambda s = 1.0: {"id": k["cn"], "image": u, "control_type": "passthrough", "strength": s}
    S = lambda n, g: step(x, n, g); g = dict(steps = k["steps"], guidance = k["guidance"])
    if S("load", lambda: {**load(c, k["load"] if not load_kw.get("dense") else k["dense"], **{a: b for a, b in load_kw.items() if a != "dense"}), "supports_controlnet": c.images_status().get("supports_controlnet")}):
        S("plain_a", lambda: pic(c, x, "plain_a", "a", **g)); S("control_a", lambda: pic(c, x, "control_a", "a", controlnet = ctl(), **g))
        if "b" in controlled: S("control_b", lambda: pic(c, x, "control_b", "b", controlnet = ctl(), **g))
        if extra: S("control_zero", lambda: pic(c, x, "control_zero", "a", controlnet = ctl(0.0), **g)); S("control_again", lambda: pic(c, x, "control_again", "a", controlnet = ctl(), **g)); S("plain_again", lambda: pic(c, x, "plain_again", "a", **g))


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, body):
    from studio_client import StudioClient
    x = {"arm": arm, "steps": {}, "at_min": round((time.time() - T0) / 60, 1)}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(float(os.environ.get("R20U_SETTLE", "10"))); body(c, x)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); x["weights"] = weights(); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:140]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "events"})[:3000], flush = True); time.sleep(4)


ARMS = {"EM": ("base", lambda c, x: example(c, x, QW, {}, ["plain_a", "control_a"])), "EG": ("head", lambda c, x: example(c, x, QW, {}, ["plain_a", "control_e"])), "OG": ("head", lambda c, x: example(c, x, OQ, {}, ["control_e", "control_a", "plain_e"])), "O16": ("head", lambda c, x: example(c, x, OQ, {"dense": True, "transformer_quant": "none"}, ["control_e", "control_a"])),
        "QM": ("base", lambda c, x: model(c, x, QW, {}, ("a",))), "QG": ("head", lambda c, x: model(c, x, QW, {}, extra = True)), "Q16": ("head", lambda c, x: model(c, x, QW, {"dense": True, "transformer_quant": "none"})), "QI": ("head", lambda c, x: model(c, x, QW, {"dense": True, "transformer_quant": "int8"}, ("a",))),
        "FG": ("head", lambda c, x: model(c, x, FX, {})), "F16": ("head", lambda c, x: model(c, x, FX, {"dense": True, "transformer_quant": "none"}))}
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "_controlnet_window_mib" in (d / "core/inference/diffusion.py").read_text(encoding = "utf-8") for k, d in trees.items()}
        for arm in os.environ.get("R20U_ORDER", "EM,EG,OG,O16").split(","): serve(arm, trees[ARMS[arm][0]], ARMS[arm][1])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
