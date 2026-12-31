#!/usr/bin/env python3
"""LoRA files of another model on an installation without PyTorch, through the server's API: FLUX.3 klein, FLUX.2 klein 4B, SDXL."""
import argparse, array, hashlib, io, json, os, random, secrets, signal, socket, struct, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r48k"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--limit", type = float, default = 40); p.add_argument("--size", type = int, default = 768); p.add_argument("--models", default = "flux3,klein4b"); p.add_argument("--dry", action = "store_true")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}, "refused": {}}; mins = lambda: (time.time() - T0) / 60
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r48k"; home = tmp / f"home_{a.state}"; home.mkdir(parents = True, exist_ok = True); pw = "r48k-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
ART = out.parent / f"r48k_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
PROMPT = "A red fox in fresh snow in front of a small wooden cabin, morning light, photo"
q3 = lambda pre, n, w = 3072: {f"{pre}.{i}.attn.to_{c}": (w, w) for i in range(n) for c in "qkv"}
LAYOUTS = {
    "flux1_layers": {**q3("transformer.transformer_blocks", 19), **q3("transformer.single_transformer_blocks", 38)},
    "flux2_klein_layers": {**q3("transformer.transformer_blocks", 5), **{f"transformer.single_transformer_blocks.{i}.attn.to_qkv_mlp_proj": (3072, 27648) for i in range(20)}},
    "flux3_layers": {**q3("transformer.mode_blocks.image", 5), **q3("transformer.txt_mode_blocks", 5), **q3("transformer.single_transformer_blocks", 28)},
    "xlabs_layers": {f"double_blocks.{i}.processor.{n}_lora{s}": (3072, o) for i in range(19) for n, o in (("qkv", 9216), ("proj", 3072)) for s in (1, 2)},
    "klein_own_layers": {**{f"diffusion_model.double_blocks.{k}.{s}_attn.qkv": (3072, 9216) for k in range(5) for s in ("img", "txt")}, **{f"diffusion_model.single_blocks.{k}.linear2": (12288, 3072) for k in range(20)}},
}
_U = {0: 320, 1: 640, 2: 1280}
def unet(ctx, downs, ups, mid):
    d = {}
    for side, rows in (("down", downs), ("up", ups)):
        for b, n_att, depth, w in rows:
            for t in range(n_att):
                for k in range(depth):
                    for at, inp in (("attn1", w), ("attn2", ctx)):
                        for c in "qkv": d[f"lora_unet_{side}_blocks_{b}_attentions_{t}_transformer_blocks_{k}_{at}_to_{c}"] = (w if c == "q" else inp, w)
    for k in range(mid):
        for at, inp in (("attn1", 1280), ("attn2", ctx)):
            for c in "qkv": d[f"lora_unet_mid_block_attentions_0_transformer_blocks_{k}_{at}_to_{c}"] = (1280 if c == "q" else inp, 1280)
    return d
LAYOUTS["sd15_layers"] = unet(768, [(0, 2, 1, 320), (1, 2, 1, 640), (2, 2, 1, 1280)], [(1, 3, 1, 1280), (2, 3, 1, 640), (3, 3, 1, 320)], 1)
LAYOUTS["sdxl_layers"] = unet(2048, [(1, 2, 2, 640), (2, 2, 10, 1280)], [(0, 3, 10, 1280), (1, 3, 2, 640)], 10)
MODELS = [("flux3", dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf"), ["flux3_layers", "flux2_klein_layers", "flux1_layers"]),
          ("klein4b", dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"), ["klein_own_layers", "xlabs_layers"]),
          ("sdxl", dict(model_path = str(tmp / "SDXL-Turbo"), gguf_filename = "sdxl-turbo-Q8_0.gguf"), ["sdxl_layers", "sd15_layers"])]
MODELS = [m for m in MODELS if m[0] in a.models.split(",")]


def convert(spec):
    """A GGUF of the whole SDXL checkpoint, made by the engine's own converter."""
    dst = Path(spec["model_path"]) / spec["gguf_filename"]
    if dst.exists(): return
    dst.parent.mkdir(parents = True, exist_ok = True); src = next((tmp / "hf/hub").glob("models--stabilityai--sdxl-turbo/snapshots/*/sd_xl_turbo_1.0_fp16.safetensors")); cli = next(f for f in home.rglob("sd-cli*") if f.is_file() and os.access(f, os.X_OK))
    q = subprocess.run([str(cli), "-M", "convert", "-m", str(src), "-o", str(dst), "--type", "q8_0"], capture_output = True, text = True, env = dict(env, LD_LIBRARY_PATH = str(cli.parent))); print("convert", cli, q.returncode, (q.stdout + q.stderr)[-400:], dst.exists() and dst.stat().st_size, flush = True)


def lora_file(path, layers, seed, rank = 4, std = 0.003):
    g = random.Random(seed); pool = array.array("f", (g.gauss(0, 1) for _ in range(1 << 18))); head, blobs, at = {}, [], 0
    xl = "processor" in next(iter(layers)); kohya = next(iter(layers)).startswith("lora_unet"); down, up = ("down.weight", "up.weight") if xl else ("lora_down.weight", "lora_up.weight") if kohya else ("lora_A.weight", "lora_B.weight")
    for n, (i, o) in layers.items():
        for part, shape, s in ((down, (rank, i), rank ** -0.5), (up, (o, rank), std)):
            c = shape[0] * shape[1]; k = g.randrange(len(pool) - c); b = array.array("f", (v * s for v in pool[k : k + c])).tobytes()
            head[f"{n}.{part}"] = {"dtype": "F32", "shape": list(shape), "data_offsets": [at, at + len(b)]}; blobs.append(b); at += len(b)
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8); path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def end(srv):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); return
        except Exception: pass


srv = None; lp = tmp / f"server_{a.state}.log"
try:
    folder = home / "loras/diffusion"; folder.mkdir(parents = True, exist_ok = True)
    for s, (n, layers) in enumerate(LAYOUTS.items()): lora_file(folder / f"{n}.safetensors", layers, 40 + s)
    print({f.name: f.stat().st_size for f in sorted(folder.iterdir())}, round(mins(), 2), "min", flush = True)
    if a.dry: raise SystemExit(0)
    from studio_client import StudioClient
    for _, spec, _l in MODELS:
        if _ == "sdxl": spec = dict(model_path = "stabilityai/sdxl-turbo", gguf_filename = "sd_xl_turbo_1.0_fp16.safetensors")
        q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", spec["model_path"], "--allow", spec["gguf_filename"], "--limit-min", "30"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); print("fetch", spec["gguf_filename"], q.returncode, (q.stdout + q.stderr)[-300:], flush = True)
    be = Path(a.checkout).resolve() / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be)])), stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
    for _ in range(400):
        if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
        try: c.health(); break
        except Exception: time.sleep(1)
    c.login(); time.sleep(8); from PIL import Image
    for m, spec, names in MODELS:
        if mins() > a.limit: r["errors"][m] = "time limit"; continue
        try:
            if m == "sdxl": convert(spec)
            t = time.time(); c.images_load(**spec, timeout = 2400, poll = 0.5); s = c.images_status(); r["loads"][m] = {**{q: s.get(q) for q in ("engine", "device", "gguf_filename")}, "s": round(time.time() - t, 1)}; print(m, r["loads"][m], flush = True)
        except Exception as ex: r["errors"][m] = str(getattr(ex, "detail", ex))[:700]; print(m, r["errors"][m], flush = True); save(); continue
        plain = None
        for n in ("plain", *names, "plain_again"):
            k = f"{m}_{n}"; loras = None if n.startswith("plain") else [{"id": n, "weight": 1.0}]
            try:
                t = time.time(); g = c.images_generate(PROMPT, timeout = 1500, seed = 11, width = a.size, height = a.size, steps = 4, guidance = 1.0, **({"loras": loras} if loras else {}))["images"][0]; raw = c.images_file(g["id"])
                im = Image.open(io.BytesIO(raw)).convert("RGB"); d = im.tobytes(); im.save(ART / f"{k}.png"); plain = plain or d
                r["pictures"][k] = {"s": round(time.time() - t, 1), "sha": hashlib.sha256(d).hexdigest()[:16], "is_plain": d == plain, "mean_to_plain": round(sum(abs(u - v) for u, v in zip(d[::7], plain[::7])) / len(d[::7]), 3)}
            except Exception as ex: r["refused" if loras else "errors"][k] = str(getattr(ex, "detail", ex))[:700]
            print(k, r["pictures"].get(k), r["refused"].get(k), r["errors"].get(k), flush = True); save()
except Exception as e: r["error"] = repr(e)[:800]
finally:
    if srv: end(srv)
    if lp.exists(): L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; r["log"] = [l[:260] for l in L if any(w in l.lower() for w in ("lora", "engine", "error"))][-120:]
r["min"] = round(mins(), 1); r["done"] = True; save(); print("done", r["min"], "min", r.get("error"))
