#!/usr/bin/env python3
"""A LoRA on the FLUX models in INT8: main (B) against the change (H) over Studio's HTTP routes, everything on Auto; kernel launches per picture, time, picture hashes.
k = FLUX.3 klein, f = FLUX.2 klein 4B, z = Z-Image-Turbo; C = the same without CUDA graphs (a graph replays its kernels without a launch call), so the counts are complete."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
import psutil
H = Path(__file__).resolve().parent; H = H / "r22z" if (H / "r22z").is_dir() else H; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json")
p.add_argument("--order"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R22Z_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R22Z_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r22z"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22z-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
REPS = int(os.environ.get("R22Z_REPS", "3")); SIDE, STEPS = 1024, 8
MODELS = {"k": (dict(model_path = "unsloth/flux-3-image-klein-FP8"), "maanavdalal/flux3-klein-halloween-lora:klein-vqx-shift4k-cosine_000002000.safetensors", {"steps": None, "guidance": None, "enhance_prompt": False}),
          "f": (dict(model_path = "black-forest-labs/FLUX.2-klein-4B", transformer_quant = "int8"), "kphil01/flux.2-klein-4b-sim-to-real:flux2-klein-4b-sim-to-real.safetensors", {"steps": None, "guidance": None, "enhance_prompt": False}),
          "z": (dict(model_path = "Tongyi-MAI/Z-Image-Turbo"), "renderartist/Classic-Painting-Z-Image-Turbo-LoRA:Classic_Painting_Z_Image_Turbo_v1_renderartist_1750.safetensors", {"steps": 8, "guidance": 0.0})}
if os.environ.get("R22Z_DRY"): d = json.loads(os.environ["R22Z_DRY"]); SIDE = 256; MODELS = {k: (d["pick"], d["lora"], {"steps": 2}) for k in "kfz"}  # a tiny local model
PROMPTS = {"a": "A red bicycle leaning against a stone wall covered in ivy, a basket with bread and flowers, morning light.", "b": "A small harbor with three wooden boats and a lighthouse on a hill, seagulls in the sky.",
           "c": "A wooden table with a bowl of oranges, a blue jug and a folded linen cloth near a window.", "d": "A narrow mountain railway bridge over a river gorge in autumn, a small steam train crossing."}
PER_STEP = 198
KEEP = re.compile(r"diffusion\.(flux_convrot_fused|flux3_step_kernels|int8_gemm|compile|cuda_graph|native|loaded|transformer_quant|lora|load_failed|memory|speed)|LoRA|lora_|out of memory|OutOfMemory|Traceback", re.I)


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


def counts(x):
    try: return json.loads((tmp / f"count_{x['arm']}.json").read_text())
    except Exception: return {}


def pic(c, x, name, key, loras = None, **kw):
    from PIL import Image
    time.sleep(1); n0 = counts(x); f = dict(width = SIDE, height = SIDE, seed = 42); f.update(kw); t = time.time()
    res = c.images_generate(f.pop("prompt", None) or PROMPTS[key], loras = [{"id": i, "weight": w} for i, w in loras or []], timeout = 2400, **f); dt = time.time() - t
    d = c.images_file(res["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); time.sleep(1); n1 = counts(x)
    if name in ("on_a1", "off_a1", "plain_a1", "on_b"): out.with_name(f"{x['arm']}_{name}.png").write_bytes(d)
    return {"gen_s": round(dt, 3), "px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "n": {k: v - n0.get(k, 0) for k, v in n1.items() if v != n0.get(k, 0)}}


def prof(c, x, name, key, loras, **kw):
    """One picture with torch.profiler over two steps in its middle."""
    q = tmp / "prof_req"; dn = Path(str(q) + ".done"); dn.unlink(missing_ok = True); q.write_text("1"); v = pic(c, x, name, key, loras, **kw)
    if dn.exists():
        d = json.loads(dn.read_text()); v["wall_s"] = d["wall_s"]; out.with_name(f"prof_{x['arm']}_{name}.txt").write_text(d["table"], encoding = "utf-8")
        import gzip
        if Path(d["trace"]).exists(): out.with_name(f"prof_{x['arm']}_{name}.json.gz").write_bytes(gzip.compress(Path(d["trace"]).read_bytes()))
    return v


def body(m, reps):
    pick, lora, kw = MODELS[m]; kw = {k: v for k, v in kw.items() if v is not None}
    def run(c, x):
        L = lambda w: [(lora, w)]; S = lambda n, f: step(x, n, f); P = lambda n, key, l = None: S(n, lambda: pic(c, x, n, key, l, **kw))
        S("load_lora", lambda: load(c, pick, L(0.8))); [P(f"on_a{i}", "a", L(0.8)) for i in range(3)]; S("on_prof", lambda: prof(c, x, "on", "a", L(0.8), **kw))
        [P(f"off_a{i}", "a") for i in range(3)]; S("off_prof", lambda: prof(c, x, "off", "a", None, **kw))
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
    e = dict(env, PYTHONPATH = str(be), PROF_REQ = str(tmp / "prof_req"), **({"UNSLOTH_DIFFUSION_CUDA_GRAPHS": "0"} if "C" in arm else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, str(H / "prof_run.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(float(os.environ.get("R22Z_SETTLE", "10"))); body(c, x)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); x["weights"] = weights(); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:140]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "events"})[:3000], flush = True); time.sleep(4)


ARMS = {m + s + n: ("head" if s == "H" else "base", body(m, 1 if "C" in n else REPS)) for m in MODELS for s in "HB" for n in ("1", "2", "C")}
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "def lora_base" in (d / "core/inference/diffusion_int8_gemm.py").read_text(encoding = "utf-8") for k, d in trees.items()}
        for part, lim in [(q, 2400) for q in ((a.order or "").split(":")[1].split(",") if ":" in (a.order or "") else ("block", "parts", "more"))]:
            f = out.with_name(f"micro_{part}.json"); log = out.with_name(f"micro_{part}.log")
            try: rc = subprocess.run(([sys.executable, "-u", str(H / "inplace.py"), "cuda"] if part == "inplace" else [sys.executable, "-u", str(H / "micro.py"), str(trees["head"]), str(f), part]), env = env, stdout = open(log, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, timeout = lim).returncode
            except Exception as e: rc = repr(e)[:200]
            r["micro_" + part] = rc; save(); print(part, rc, log.read_text(encoding = "utf-8", errors = "replace")[-3000:], flush = True)
        for arm in [q for q in (a.order or "kH1").split(":")[0].split(",") if q]: serve(arm, trees[ARMS[arm][0]], ARMS[arm][1])
        if ":" in (a.order or ""): save(); raise SystemExit(0)
        f = out.with_name("micro_tune.json"); log = out.with_name("micro_tune.log")
        try: r["micro_tune"] = subprocess.run([sys.executable, "-u", str(H / "micro.py"), str(trees["head"]), str(f), "tune"], env = env, stdout = open(log, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, timeout = 2400).returncode
        except Exception as e: r["micro_tune"] = repr(e)[:200]
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
