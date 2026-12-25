#!/usr/bin/env python3
"""MiniMax-H3-Image with a LoRA on Radeon, main against the change, over Studio's HTTP routes. The first arm starts with nothing downloaded, so what each load fetches is seen."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
import psutil
H = Path(__file__).resolve().parent / "r23c"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R23C_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R23C_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r23c"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r23c-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
SIDE, STEPS = int(os.environ.get("R23C_SIDE", "2048")), int(os.environ.get("R23C_STEPS", "6"))
PICK = dict(model_path = "MiniMaxAI/MiniMax-H3-Image"); LORA = "Nebsh/Seedreamstyle-H3-6K:Seedreamstyle_H3_Resume_6K.safetensors"; W = 0.8
LORA2 = "Nebsh/Seedreamstyle-H3-6K:checkpoints/Seedreamstyle_H3_2K.safetensors"; KEYS = os.environ.get("R23C_KEYS", "abcdefgh")
PROMPTS = {"a": "A red bicycle leaning against a stone wall covered in ivy, a basket with bread and flowers, morning light.", "b": "A small harbor with three wooden boats and a lighthouse on a hill, seagulls in the sky.",
           "c": "A wooden table with a bowl of oranges, a blue jug and a folded linen cloth near a window.", "d": "A narrow mountain railway bridge over a river gorge in autumn, a small steam train crossing.",
           "e": "A bakery window at dawn with loaves on wooden shelves and a chalk sign, wet street in front.", "f": "A tabby cat asleep on a stack of old books beside a brass lamp.",
           "g": "An older gardener with a straw hat holding a crate of tomatoes in a greenhouse, soft light.", "h": "A snow covered village square at night with lanterns and a clock tower."}
PROMPTS = {k: "seedreamstyle. " + v for k, v in PROMPTS.items()}
KEEP = re.compile(r"diffusion\.(loaded|transformer_quant|lora|load_failed|memory|speed)|LoRA|lora_|h3_image|fast_upload|rocm_shared|out of memory|OutOfMemory|Traceback", re.I)


class Peak(threading.Thread):
    """Lowest free RAM while something runs (the card shares it)."""
    def __init__(self): super().__init__(daemon = True); self.ram = 1 << 60; self.on = True; self.start()
    def run(self):
        while self.on: self.ram = min(self.ram, psutil.virtual_memory().available); time.sleep(0.2)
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
    return {**{k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "offload_policy", "speed_mode", "supports_lora", "lora_unavailable_reason", "load_lora_specs", "baked_loras")}, "quant": (s.get("resolved") or {}).get("transformer_quant"), "specs": s.get("baked_lora_specs"), "hub_gb": round(sum(weights().values()), 2), "transformer_files": [k for k in weights() if "/transformer/" in k]}


class Steps(threading.Thread):
    """When each denoising step was first reported, from Studio's progress route."""
    def __init__(self, c): super().__init__(daemon = True); self.c = c; self.t = {}; self.on = True; self.start()
    def run(self):
        while self.on:
            try: n = (self.c.images_generate_progress() or {}).get("step"); n = int(n or 0); self.t = {} if self.t and n < max(self.t) else self.t; n and self.t.setdefault(n, time.perf_counter())
            except Exception: pass
            time.sleep(0.05)
    def end(self):
        self.on = False; self.join(); k = sorted(self.t); return round((self.t[k[-1]] - self.t[k[0]]) / (k[-1] - k[0]), 3) if len(k) > 2 else None


def pic(c, x, name, key, loras = None, **kw):
    from PIL import Image
    f = dict(width = SIDE, height = SIDE, seed = 42); f.update(kw)
    st = Steps(c); res = c.images_generate(f.pop("prompt", None) or PROMPTS[key], loras = [{"id": i, "weight": w} for i, w in loras or []], timeout = 2400, **f)
    sp = st.end(); d = c.images_file(res["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{x['arm']}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size, "s_step": sp}


def plan(c, loras, **pin):
    """What the page announces before a load."""
    d = c.images_download_plan(PICK["model_path"], loras = loras, **pin)
    return {"total": round((d.get("total_bytes") or 0) / 1e9, 2), "raw": json.dumps(d)[:1500]}


def body(kind, **pin):
    k = [(LORA, W)]
    def run(c, x):
        S = lambda n, f: step(x, n, f); P = lambda n, key, l = None, **kw: S(n, lambda: pic(c, x, n, key, l, **{"steps": STEPS, "guidance": 1.0, **kw}))
        plain = lambda: (S("load_plain", lambda: load(c, PICK, **pin)), P("plain_warm", "a", seed = 7), [P("plain_" + q, q) for q in KEYS])
        S("plan_lora", lambda: plan(c, k, **pin)); S("plan_plain", lambda: plan(c, None, **pin))
        if kind == "plain": plain(); return
        if S("load_lora", lambda: load(c, PICK, k, **pin)) is not True: return
        P("lora_warm", "a", k, seed = 7); [P("lora_" + q, q, k) for q in KEYS]
        if kind == "short": return
        S("load_04", lambda: load(c, PICK, [(LORA, 0.4)], **pin)); P("w04_a", "a", [(LORA, 0.4)])
        S("load_two", lambda: load(c, PICK, [(LORA, 0.4), (LORA2, 0.4)], **pin)); P("two_a", "a", [(LORA, 0.4), (LORA2, 0.4)])
        plain(); S("load_again", lambda: load(c, PICK, k, **pin)); P("again_a", "a", k)
    return run


def stop(srv):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, body, extra):
    from studio_client import StudioClient
    x = {"arm": arm, "steps": {}, "at_min": round((time.time() - T0) / 60, 1)}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **extra, **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(float(os.environ.get("R23C_SETTLE", "10"))); body(c, x)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); x["weights"] = weights(); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:140]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "events"})[:3000], flush = True); time.sleep(4)


# (tree, body, extra environment): H = change, B = main; S = card budget that streams the model, U = budgets of a 64 GB machine, N = 16-bit picked by hand, no LoRA
STREAM, SMALL = {"UNSLOTH_H3_IMAGE_VRAM_GB": "17"}, {"UNSLOTH_H3_IMAGE_VRAM_GB": "48", "UNSLOTH_H3_IMAGE_HOST_GB": "52"}
ARMS = {"H1": ("head", body("full"), {}), "B1": ("base", body("full"), {}), "HI": ("head", body("short", transformer_quant = "int8"), {}), "BI": ("base", body("short", transformer_quant = "int8"), {}),
        "N1": ("base", body("plain", transformer_quant = "none"), {}), "HS": ("head", body("short"), STREAM), "HU": ("head", body("short"), SMALL), "BU": ("base", body("short"), SMALL)}
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "def merge_parts_" in (d / "core/inference/diffusion_lora_quant_merge.py").read_text(encoding = "utf-8") for k, d in trees.items()}
        for arm in os.environ.get("R23C_ORDER", "H1,B1,HS,N1,HU,BU" if os.name != "nt" else "H1,BI,HI,B1").split(","): KEYS = os.environ.get("R23C_KEYS") or ("ab" if arm in ("HI", "BI", "HU", "BU") else "abcdefgh"); serve(arm, trees[ARMS[arm][0]], *ARMS[arm][1:])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
