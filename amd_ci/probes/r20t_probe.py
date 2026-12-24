#!/usr/bin/env python3
"""A GGUF image model with a LoRA already selected, main against the change, over Studio's HTTP routes, everything on Auto. Each side starts its own server: the LoRA is switched on after the load, then the model is
loaded again with the LoRA in the request, as the Images page does on Reapply. ZM / ZP = Z-Image-Turbo Q4_K_M on main / change, QM / QP = Qwen-Image-Edit 2511 Q4_K_M with the 4-step Lightning LoRA."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r20t"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R20T_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R20T_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r20t"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r20t-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R20T_CFG") or "{}")  # a tiny local model for a dry run
Z = {"model_path": "unsloth/Z-Image-Turbo-GGUF", "gguf_filename": "z-image-turbo-Q4_K_M.gguf", **CFG.get("z", {})}; Z2 = CFG.get("z2", "z-image-turbo-Q5_K_M.gguf")
Q = dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q4_K_M.gguf")
KIDS, PIXEL = CFG.get("loras", ["ostris/z_image_turbo_childrens_drawings", "tarn59/pixel_art_style_lora_z_image_turbo"])
LIGHT = CFG.get("wrong", "lightx2v/Qwen-Image-Edit-2511-Lightning:Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors")
SIDE, STEPS = CFG.get("side", 1024), CFG.get("steps", 8)
PROMPTS = {"a": "A red bicycle leaning against a stone wall covered in ivy, a basket with bread and flowers, morning light.", "b": "A small harbor with three wooden boats and a lighthouse on a hill, seagulls in the sky."}
KEEP = re.compile(r"diffusion\.(loaded|transformer_quant|lora|load_failed|memory|speed)|LoRA|lora_|out of memory|OutOfMemory|Traceback", re.I)


class Peak(threading.Thread):
    """Lowest free RAM while something runs (the card shares it)."""
    def __init__(self): super().__init__(daemon = True); self.ram = 1 << 60; self.on = True; self.start()
    def run(self):
        while self.on: self.ram = min(self.ram, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024); time.sleep(0.2)
    def end(self): self.on = False; self.join(); return {"ram_free_gb": round(self.ram / 1e9, 1)}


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
    c.images_load(**m, loras = loras, timeout = 3600, poll = 0.3, **kw); s = c.images_status()
    return {**{k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "offload_policy", "speed_mode", "supports_lora", "lora_unavailable_reason", "load_lora_specs", "baked_loras")}, "quant": (s.get("resolved") or {}).get("transformer_quant"), "speed": (s.get("resolved") or {}).get("speed_mode")}


def pic(c, x, name, key, loras = None, **kw):
    from PIL import Image
    f = dict(width = SIDE, height = SIDE, steps = STEPS, guidance = 0.0, seed = 42); f.update(kw)
    res = c.images_generate(f.pop("prompt", None) or PROMPTS[key], loras = [{"id": i, "weight": w} for i, w in loras or []], timeout = 2400, **f)
    d = c.images_file(res["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{x['arm']}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def state(c): s = c.images_status(); return {"loaded": s.get("loaded"), "gguf": s.get("gguf_filename")}
def plan(c, m, loras = None, **kw):
    q = c.images_download_plan(**m, loras = loras, **kw); return {"total_gb": round((q.get("total_bytes") or 0) / 1e9, 2), "missing_gb": round((q.get("missing_bytes") or q.get("remaining_bytes") or 0) / 1e9, 2), "files": [e.get("filename") or e.get("path") or e.get("repo_id") for e in q.get("entries") or []][:40]}


def zimage(c, x):
    k = [(KIDS, 0.8)]; two = [(KIDS, 0.6), (PIXEL, 0.6)]; S = lambda n, f: step(x, n, f); P = lambda n, key, l = None, **kw: S(n, lambda: pic(c, x, n, key, l, **kw))
    S("plan_plain", lambda: plan(c, Z)); S("plan_lora", lambda: plan(c, Z, k))
    S("load_plain", lambda: load(c, Z)); P("plain_a", "a"); P("plain_b", "b"); P("later_a", "a", k); P("later_b", "b", k); P("later_two", "a", two)
    S("load_lora", lambda: load(c, Z, k)); S("after_load_lora", lambda: state(c)); P("first_a", "a", k); P("first_b", "b", k); P("first_plain", "a")
    S("load_two", lambda: load(c, Z, two)); P("first_two", "a", two)
    S("unload", lambda: c.images_unload() and None); S("load_after_unload", lambda: load(c, Z, k)); P("unloaded_a", "a", k)
    m2 = dict(Z, gguf_filename = Z2); S("other_plain", lambda: load(c, m2)); P("other_later", "a", k); S("other_lora", lambda: load(c, m2, k)); P("other_first", "a", k)
    S("low_plain", lambda: load(c, Z, memory_mode = "low_vram")); P("low_later", "a", k); S("low_lora", lambda: load(c, Z, k, memory_mode = "low_vram")); P("low_first", "a", k)
    S("max_lora", lambda: load(c, Z, k, speed_mode = "max")); P("max_first", "a", k); S("off_lora", lambda: load(c, Z, k, speed_mode = "off")); P("off_first", "a", k)
    S("offline_lora", lambda: load(c, Z, k, local_files_only = True)); P("offline_a", "a", k)
    S("int8_lora", lambda: load(c, Z, k, transformer_quant = "int8")); S("after_int8", lambda: state(c))
    S("wrong_load", lambda: load(c, Z, [(LIGHT, 1.0)])); P("wrong_pic", "a", [(LIGHT, 1.0)]); P("wrong_again", "a", [(LIGHT, 1.0)]); S("after_wrong", lambda: state(c)); P("after_wrong_plain", "a")


def edit(c, x):
    l = [(LIGHT, 1.0)]; S = lambda n, f: step(x, n, f); src = next((q for q in (out.with_name("ZP_plain_a.png"), out.with_name("ZM_plain_a.png")) if q.exists()), None)
    kw = dict(prompt = "Make the bicycle blue and put snow on the ground.", workflow = "edit", init_image = "data:image/png;base64," + base64.b64encode(src.read_bytes()).decode(), steps = 4, guidance = 1.0)
    P = lambda n, lo = None: S(n, lambda: pic(c, x, n, "a", lo, **kw))
    S("plan_plain", lambda: plan(c, Q)); S("plan_lora", lambda: plan(c, Q, l))
    S("load_plain", lambda: load(c, Q)); P("plain"); P("later", l); S("load_lora", lambda: load(c, Q, l)); S("after_load_lora", lambda: state(c)); P("first", l)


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
        c.login(); time.sleep(float(os.environ.get("R20T_SETTLE", "10"))); body(c, x)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); x["weights"] = weights(); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:140]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "events"})[:3000], flush = True); time.sleep(4)


ARMS = {"ZM": ("base", zimage), "ZP": ("head", zimage), "QM": ("base", edit), "QP": ("head", edit)}
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "max_off_for_lora" in (d / "core/inference/diffusion.py").read_text(encoding = "utf-8") for k, d in trees.items()}
        for arm in os.environ.get("R20T_ORDER", "ZM,ZP,QM,QP").split(","): serve(arm, trees[ARMS[arm][0]], ARMS[arm][1])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
