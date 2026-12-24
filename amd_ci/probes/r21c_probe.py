#!/usr/bin/env python3
"""A LoRA selected on Radeon: main against the change, over Studio's HTTP routes, everything on Auto. The first arm of a model starts with nothing downloaded, so what a load with a LoRA fetches is seen.
q = Qwen-Image-2.1, k = FLUX.3 klein, z = Z-Image-Turbo; m = MOSS-Image; H = change, B = main, N = 16-bit picked by hand."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
import psutil
H = Path(__file__).resolve().parent / "r21c"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R21C_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R21C_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r21c"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r21c-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = {}; SIDE, STEPS = 1024, 8
MODELS = {"q": (dict(model_path = "Qwen/Qwen-Image-2.1"), "prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA:Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors", {"steps": 8}),
          "k": (dict(model_path = "unsloth/flux-3-image-klein-FP8"), "maanavdalal/flux3-klein-halloween-lora:klein-vqx-shift4k-cosine_000002000.safetensors", {"steps": None, "guidance": None, "enhance_prompt": False}),
          "m": (dict(model_path = "OpenMOSS-Team/MOSS-Image-SFT"), "ai-characters/Semi-Realistic-Concept-Art_for_MOSS-Image-Base:MOSS-Image-Base_LoRa_by-AI_Characters_STYLE_SemiRealisticDigitalConceptArt_v3_TRIGGER$artwork$.safetensors", {"steps": 20}),
          "z": (dict(model_path = "Tongyi-MAI/Z-Image-Turbo"), "renderartist/Classic-Painting-Z-Image-Turbo-LoRA:Classic_Painting_Z_Image_Turbo_v1_renderartist_1750.safetensors", {"steps": 8, "guidance": 0.0})}
if os.environ.get("R21C_DRY"): d = json.loads(os.environ["R21C_DRY"]); SIDE = 256; MODELS = {k: (d["pick"], d["lora"], {"steps": 2}) for k in "qkz"}  # a tiny local model
PROMPTS = {"a": "A red bicycle leaning against a stone wall covered in ivy, a basket with bread and flowers, morning light.", "b": "A small harbor with three wooden boats and a lighthouse on a hill, seagulls in the sky.",
           "c": "A wooden table with a bowl of oranges, a blue jug and a folded linen cloth near a window.", "d": "A narrow mountain railway bridge over a river gorge in autumn, a small steam train crossing."}
KEEP = re.compile(r"diffusion\.(loaded|transformer_quant|lora|load_failed|memory|speed)|LoRA|lora_|out of memory|OutOfMemory|Traceback", re.I)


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


def pic(c, x, name, key, loras = None, **kw):
    from PIL import Image
    f = dict(width = SIDE, height = SIDE, seed = 42); f.update(kw)
    res = c.images_generate(f.pop("prompt", None) or PROMPTS[key], loras = [{"id": i, "weight": w} for i, w in loras or []], timeout = 2400, **f)
    d = c.images_file(res["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{x['arm']}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def body(m, more, **pin):
    pick, lora, kw = MODELS[m]; pick = {**pick, **pin}; kw = {k: v for k, v in kw.items() if v is not None}
    def run(c, x):
        k = [(lora, 0.8)]; S = lambda n, f: step(x, n, f); P = lambda n, key, l = None: S(n, lambda: pic(c, x, n, key, l, **kw))
        S("load_lora", lambda: load(c, pick, k)); [P("lora_" + q, q, k) for q in ("abcd" if more else "ab")]
        if more: P("lora04_a", "a", [(lora, 0.4)]); P("off_a", "a"); P("off_b", "b"); P("back_a", "a", k)
        if more: S("load_plain", lambda: load(c, pick)); P("plain_a", "a"); P("plain_b", "b")
        S("load_again", lambda: load(c, pick, k)); P("again_a", "a", k)
    return run


def stop(srv):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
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
        c.login(); time.sleep(float(os.environ.get("R21C_SETTLE", "10"))); body(c, x)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); x["weights"] = weights(); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:140]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "events"})[:3000], flush = True); time.sleep(4)


ARMS = {m + s + n: ("head" if s == "H" else "base", body(m, n == "1")) for m in MODELS for s in "HB" for n in "12"}; ARMS["qN1"] = ("head", body("q", True, transformer_quant = "none")); ARMS["mN1"] = ("head", body("m", True, transformer_quant = "none")); ARMS["mP1"] = ("base", body("m", False, transformer_quant = "none"))
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "_native_layers_as_linears" in (d / "core/inference/diffusion_lora_files.py").read_text(encoding = "utf-8") for k, d in trees.items()}
        for arm in os.environ.get("R21C_ORDER", "mP1,mN1,mH1,mH2" if os.name != "nt" else "qH1,qB1,qH2,qB2,kH1,kB1").split(","): serve(arm, trees[ARMS[arm][0]], ARMS[arm][1])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
