#!/usr/bin/env python3
"""FLUX.2 klein 4B on an installation without PyTorch, through the server's API: the plain picture before and after LoRAs. State base: the 16-bit GGUF file, state head: Q4_K_M."""
import argparse, io, json, os, secrets, signal, socket, struct, subprocess, sys, time, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent / "r48o"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--limit", type = float, default = 40)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; mins = lambda: (time.time() - T0) / 60
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r48on"; home = tmp / f"home_{a.state}"; home.mkdir(parents = True, exist_ok = True); pw = "r48o-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
ART = out.parent / f"r48on_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
NAME = "flux-2-klein-4b-F16.gguf" if a.state == "base" else "flux-2-klein-4b-Q4_K_M.gguf"
PROMPT = "A red fox in fresh snow in front of a small wooden cabin, morning light, photo"
A, B, half = [{"id": "lora_a", "weight": 1.0}], [{"id": "lora_b", "weight": 1.0}], [{"id": "lora_a", "weight": 0.5}]
STORY = [("plain", None), ("plain", None), ("A", A), ("plain", None), ("B", B), ("plain", None), ("A", A), ("plain", None)] + [("B", B), ("A", A), ("A0.5", half)] * 3 + [("B", B), ("plain", None), ("reload", None), ("B", B), ("plain", None)]


def lora_file(path, seed):
    """Noise of rank 8 on the attention of klein 4B, in the maker's layer names, without numpy."""
    import array, random
    g = random.Random(seed); head, blobs, at = {}, [], 0
    for n, (i, o) in {**{f"double_blocks.{k}.{s}_attn.qkv": (3072, 9216) for k in range(5) for s in ("img", "txt")}, **{f"single_blocks.{k}.linear2": (12288, 3072) for k in range(20)}}.items():
        for part, shape, std in (("lora_A", (8, i), 8 ** -0.5), ("lora_B", (o, 8), 0.002)):
            b = array.array("f", (g.gauss(0, std) for _ in range(shape[0] * shape[1]))).tobytes(); head[f"diffusion_model.{n}.{part}.weight"] = {"dtype": "F32", "shape": list(shape), "data_offsets": [at, at + len(b)]}; blobs.append(b); at += len(b)
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8); path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def end(srv):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); return
        except Exception: pass


srv = None; lp = tmp / f"server_{a.state}.log"
try:
    from studio_client import StudioClient
    folder = home / "loras/diffusion"; folder.mkdir(parents = True, exist_ok = True)
    for n, s in (("lora_a", 40), ("lora_b", 41)): lora_file(folder / f"{n}.safetensors", s)
    for x in (NAME,):
        q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", "unsloth/FLUX.2-klein-4B-GGUF", "--allow", x, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); print("fetch", x, q.returncode, (q.stdout + q.stderr)[-300:], flush = True)
    be = Path(a.checkout).resolve() / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be)])), stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
    for _ in range(400):
        if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
        try: c.health(); break
        except Exception: time.sleep(1)
    c.login(); time.sleep(8); spec = dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = NAME)
    def load(k):
        t = time.time(); c.images_load(**spec, timeout = 5400, poll = 0.5); s = c.images_status(); r["loads"][k] = {**{q: s.get(q) for q in ("engine", "device", "gguf_filename")}, "s": round(time.time() - t, 1)}; print(k, r["loads"][k], flush = True)
    load("first"); seen = {}; px = {}
    for i, (tag, loras) in enumerate(STORY):
        k = f"{i:02d}_{tag}"
        if mins() > a.limit: r["errors"][k] = "time limit"; break
        if tag == "reload": c.images_unload(); time.sleep(3); load("again"); seen = {t: v + ["reload"] for t, v in seen.items()}; continue
        try:
            t = time.time(); g = c.images_generate(PROMPT, timeout = 3000, seed = 11, width = 1024, height = 1024, steps = 4, guidance = 1.0, **({"loras": loras} if loras else {}))["images"][0]; raw = c.images_file(g["id"]); x = r["pictures"][k] = {"s": round(time.time() - t, 1)}
            from PIL import Image
            im = Image.open(io.BytesIO(raw)).convert("RGB"); d = im.tobytes(); x["sha"] = hashlib.sha256(d).hexdigest()[:16]; px[k] = d; im.save(ART / f"{k}.png")
            for name, o in (("to_first", next(iter(seen.get(tag, [])), None)),):
                if o: q = [abs(u - v) for u, v in zip(d[::7], px[o][::7])]; x[name] = {"of": o, "same": d == px[o], "mean": round(sum(q) / len(q), 3), "max": max(q)}
            seen.setdefault(tag, []).append(k)
        except Exception as ex: r["errors"][k] = str(getattr(ex, "detail", ex))[:700]
        print(k, r["pictures"].get(k), r["errors"].get(k), flush = True); save()
except Exception as e: r["error"] = repr(e)[:800]
finally:
    if srv: end(srv)
    L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]
    r["log"] = [l[:260] for l in L if any(w in l.lower() for w in ("lora", "engine", "sd_cpp", "error"))][-120:]
r["min"] = round(mins(), 1); r["done"] = True; save(); print("done", r["min"], "min", r.get("error"))
