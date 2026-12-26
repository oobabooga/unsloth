#!/usr/bin/env python3
"""Studio over its HTTP routes, new installation each time: a GGUF picture model, then a restart and FLUX.2 klein 4B in 16 bits (page open 10 s, then load and first picture timed), then an INT8 model
and one more restart. Order base, head, head, base after one round that only fetches files."""
import argparse, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r30h"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--order", default = "base,head,head,base"); p.add_argument("--waits", default = "10"); p.add_argument("--short", action = "store_true"); p.add_argument("--budget", type = float, default = 45)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"want": len(a.order.split(",")) * len(a.waits.split(",")), "state": a.state, "order": a.order, "rounds": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R30H_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r30h"; tmp.mkdir(parents = True, exist_ok = True); pw = "r30h-" + secrets.token_hex(8)
MIRROR = os.environ.get("HF_ENDPOINT", ""); ENV = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "HF_ENDPOINT"}
ENV.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
G = (dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf"), 8); K = (dict(model_path = "black-forest-labs/FLUX.2-klein-4B", transformer_quant = "none", text_encoder_quant = "none"), 4); I = (dict(model_path = "Tongyi-MAI/Z-Image-Turbo", transformer_quant = "int8"), 8)
LOG = re.compile(r"Radeon start checks|compile probe|parity probe|page_read|waited|media (page|imports)|diffusion\.loaded|engine:|Traceback|load_failed", re.I)
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
def stop(s):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(s.pid)], capture_output = True); s.wait(60); return
    try: os.killpg(s.pid, signal.SIGTERM); s.wait(60)
    except Exception: s.kill()
def start(name, home, be, model, wait, base_url = None):
    """One server: page opened, `wait` seconds, load, one picture, stop."""
    from studio_client import StudioClient
    from PIL import Image
    x = {"name": name}; lp = tmp / f"{name}.log"; env = dict(ENV, UNSLOTH_STUDIO_HOME = str(home), PYTHONPATH = str(be), HF_ENDPOINT = base_url or "https://huggingface.co", **({} if Path(home).exists() else {"UNSLOTH_STUDIO_PASSWORD": pw}))
    Path(home).mkdir(parents = True, exist_ok = True)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = env, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(300):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); c.images_gallery(); time.sleep(wait); m, steps = model; t = time.time(); c.images_load(**m, timeout = 2400, poll = 0.1); x["load_s"] = round(time.time() - t, 2); q = c.images_status(); x["status"] = {k: q.get(k) for k in ("engine", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "speed_mode")}
        d = c.images_file(c.images_generate("A lighthouse on a rocky coast at dusk, waves, wide photo.", timeout = 900, width = 1024, height = 1024, steps = steps, seed = 42)["images"][0]["id"]); x["click_to_picture_s"] = round(time.time() - t, 2); x["px"] = hashlib.sha256(Image.open(io.BytesIO(d)).convert("RGB").tobytes()).hexdigest()[:16]
        t = time.time(); c.images_generate("A lighthouse on a rocky coast at dusk, waves, wide photo.", timeout = 900, width = 1024, height = 1024, steps = steps, seed = 43); x["second_picture_s"] = round(time.time() - t, 2); x["ok"] = True
    except Exception as e: x["error"] = str(getattr(e, "detail", e))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if pw not in l]; x["log"] = [l[:420] for l in L if LOG.search(l)][:60]; x["checks_ran"] = any("start checks answered" in l for l in L); x["tail"] = [] if x.get("ok") else [l[:300] for l in L[-30:]]
        x["records"] = {f.parent.name + "/" + f.name[:12]: {k: v for k, v in json.loads(f.read_text(encoding = "utf-8")).items() if k != "files"} for f in Path(home).rglob("page_read_ahead/*.json")}; say(json.dumps({k: v for k, v in x.items() if k not in ("log", "tail")})); time.sleep(4)
    return x
try:
    head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; trees = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
    r["trees"] = {k: "def check_asked" in (d / "core/inference/page_read_ahead.py").read_text(encoding = "utf-8") for k, d in trees.items()}; save()
    os.environ["HUBPIN_MIRROR"] = MIRROR or "https://huggingface.co"; import hubpin; url = hubpin.start()
    r["fetch"] = [start(f"fetch_{n}", tmp / "home_fetch", head, m, 1, url) for n, m in (("gguf", G), ("klein", K), ("int8", I))]; save()
    for i, (w0, s) in enumerate((int(w), s) for w in a.waits.split(",") for s in a.order.split(",")):
        if (time.time() - T0) / 60 > a.budget: r["cut"] = i; break
        h = tmp / f"home_{i}"; v = {"tree": s, "wait": w0, "starts": []}; r["rounds"].append(v)
        for n, m, w in (("1_gguf", G, w0), ("2_klein", K, w0), ("3_int8", I, w0), ("4_klein", K, w0))[:2 if a.short else 4]: v["starts"].append(start(f"{i}_{s}_{n}", h, trees[s], m, w)); save()
    r["done"] = True
except Exception: import traceback; r["error"] = traceback.format_exc()[-1500:]; print(r["error"], flush = True)
save()
