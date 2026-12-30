#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: one LoRA under several kinds of layer names on the native engine, main against the change."""
import argparse, base64, hashlib, io, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "x3l"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "x3l"; tmp.mkdir(parents = True, exist_ok = True); pw = "x3l-" + secrets.token_hex(8); O = out.parent / "x3l"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
FOX = "A red fox sitting in fresh snow in front of a wooden cabin at dusk, warm light in the window, photo"; GIRL = "A young woman with a red umbrella in a rainy street at night, neon signs, anime"; MAN = "Portrait of an old fisherman with a grey beard and a yellow raincoat on a harbour pier, soft overcast light, photo"
KLEIN = dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"); QWEN = dict(model_path = "unsloth/Qwen-Image-2512-GGUF", gguf_filename = "qwen-image-2512-Q4_K_M.gguf"); KREA = dict(model_path = "vantagewithai/Krea-2-Turbo-GGUF", gguf_filename = "krea2_turbo-Q4_K_M.gguf")
LAYERS = {  # layer: (in, out); small LoRAs made here, so the same numbers can be saved under every kind of name
    "klein": {f"transformer_blocks.{b}.attn.{q}": (3072, 3072) for b in range(5) for q in ("to_q", "to_v")},
    "qwen": {"img_in": (64, 3072), "txt_in": (3584, 3072), "norm_out.linear": (3072, 6144), "time_text_embed.timestep_embedder.linear_1": (256, 3072), "time_text_embed.timestep_embedder.linear_2": (3072, 3072)},
    "krea": {"img_in": (64, 6144), "txt_in.linear_1": (2560, 6144), "txt_in.linear_2": (6144, 6144), "final_layer.linear": (6144, 64), "time_embed.linear_1": (256, 6144), "time_embed.linear_2": (6144, 6144), "time_mod_proj": (6144, 36864), **{f"transformer_blocks.{b}.attn.to_gate": (6144, 6144) for b in range(28)}}}
NAMES = {"dots": lambda l: (f"transformer.{l}.lora_A.weight", f"transformer.{l}.lora_B.weight"), "kohya": lambda l: tuple("lora_unet_" + l.replace(".", "_") + x for x in (".lora_down.weight", ".lora_up.weight")), "small": lambda l: (f"transformer.{l}.lora_a.weight", f"transformer.{l}.lora_b.weight"),
         "downup": lambda l: (f"transformer.{l}.lora.down.weight", f"transformer.{l}.lora.up.weight"), "default": lambda l: (f"transformer.{l}.lora_A.default.weight", f"transformer.{l}.lora_B.default.weight")}
SIZE = {"klein": 0.012, "qwen": 0.004, "krea": 0.002}


def make_loras():
    import torch
    from safetensors.torch import save_file
    d = tmp / "loras"; d.mkdir(exist_ok = True)
    for fam, layers in LAYERS.items():
        g = torch.Generator().manual_seed(11); t = {l: (torch.randn(8, i, generator = g) / 8 ** 0.5, torch.randn(o, 8, generator = g) * SIZE[fam]) for l, (i, o) in layers.items()}
        for kind, name in NAMES.items(): save_file({n: x.contiguous() for l, ab in t.items() for n, x in zip(name(l), ab)}, str(d / f"{fam}_{kind}.safetensors"))
    return d


LOCAL = {f"{f}_{k}" for f in LAYERS for k in NAMES}
def shots(fam, prompt, steps, guidance, kinds): return [(f"{fam}_{k}", prompt, 6, steps, guidance, None if k == "off" else f"{fam}_{k}", 1.0, PX[fam]) for k in kinds]
PX = {"klein": 1024, "qwen": 768, "krea": 768}; KA, QA, RA = (FOX, 4, 1.0), (MAN, 12, 4.0), (GIRL, 8, 0.0)
PLAN = {"klein": [("klein_main", "base", "sd_cpp", KLEIN, shots("klein", *KA, ("off", "dots", "kohya", "small", "downup", "default"))), ("klein_change", "head", "sd_cpp", KLEIN, shots("klein", *KA, ("off", "dots", "kohya", "small", "downup", "default")))],
        "qwen": [("qwen_main", "base", "sd_cpp", QWEN, shots("qwen", *QA, ("off", "dots", "kohya"))), ("qwen_change", "head", "sd_cpp", QWEN, shots("qwen", *QA, ("off", "dots", "kohya", "small")))],
        "krea": [("krea_main", "base", "sd_cpp", KREA, shots("krea", *RA, ("off", "dots", "kohya"))), ("krea_change", "head", "sd_cpp", KREA, shots("krea", *RA, ("off", "dots", "kohya", "small")))]}; PLAN = [x for k in a.plan.split(",") for x in PLAN[k]]


def show_engine_lines(be):
    """The engine's own line about the LoRA goes into the server log (measuring only)."""
    f = be / "core/inference/sd_cpp_server.py"; s = f.read_text(encoding = "utf-8"); mark = "                self._tail.append(line)\n"
    if "X3L_ENGINE" not in s: assert s.count(mark) == 1; f.write_text(s.replace(mark, mark + '                if "lora" in line.lower() or "[W]" in line or "[E]" in line or "nan" in line.lower():\n                    print("X3L_ENGINE", line[:300], flush = True)\n'), encoding = "utf-8")


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(arm, tree, engine, model, shots):
    from PIL import Image
    from studio_client import API, StudioClient
    x = {"tree": arm, "shots": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; uh = tmp / f"user_{arm}"; (uh / "studio/loras/diffusion").mkdir(parents = True, exist_ok = True); [shutil.copy(f, uh / "studio/loras/diffusion" / f.name) for f in (tmp / "loras").glob("*.safetensors")]; be = TREE[tree]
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
        cat = c.get("/api/models/diffusion-loras"); cat = cat.get("loras", cat) if isinstance(cat, dict) else cat; ids = {str(q.get("id")).rsplit("-", 1)[0] if str(q.get("id")).rsplit("-", 1)[0] in LOCAL else str(q.get("id")): q.get("id") for q in cat}; x["catalog"] = {k: v for k, v in ids.items() if k in LOCAL}; q = c.images_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: q.get(k) for k in ("engine", "family", "gguf_filename", "supports_lora")}; print(arm, "LOAD", x["load_s"], json.dumps(x["status"]), flush = True); save()
        for name, prompt, seed, steps, guidance, lora, *more in shots:
            if (time.time() - T0) / 60 > a.lim: x["cut"] = name; print("CUT", name, flush = True); break
            k = {"name": name, "lora": lora}; x["shots"].append(k); n = len(lines()); t = time.time(); weight = more[0] if more else 1.0; px = int(os.environ.get("R33_PX") or (more[1] if len(more) > 1 else 1024))
            try:
                g = c.images_generate(prompt, timeout = 3000, width = px, height = px, steps = steps, guidance = guidance, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **({"loras": [{"id": ids[lora], "weight": weight}]} if lora else {}), )["images"][0]
                k["s"] = round(time.time() - t, 1); d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); k.update(size = im.size, recorded = g.get("loras"), px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); (O / f"{name}_{arm.rsplit('_', 1)[1]}.png").write_bytes(d)
            except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
            time.sleep(0.5); k["engine_lines"] = [l[12:312] for l in lines()[n:] if l.startswith("X3L_ENGINE")][-6:]; print(arm, json.dumps(k), flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lines() if "assword" not in l and pw not in l]; (O / f"server_{arm}.log").write_text("\n".join(l[:600] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["trees"] = {k: v.exists() for k, v in TREE.items()}; print(json.dumps(r), flush = True)
    make_loras()
    for be in TREE.values(): show_engine_lines(be)
    for arm in PLAN:
        if arm[0] in (os.environ.get("R33_ONLY") or arm[0]).split(","): serve(*arm)
except Exception as e: r["error"] = repr(e)[:800]
def differences():
    import numpy as np
    from PIL import Image
    r["differs"] = {}
    for x in r["runs"]:
        fam, side = x["tree"].rsplit("_", 1); px = {k["name"][len(fam) + 1:]: np.asarray(Image.open(O / f"{k['name']}_{side}.png").convert("RGB")).astype(int) for k in x["shots"] if k.get("size")}
        for k, v in px.items():
            r["differs"][f"{x['tree']} {k}"] = {t: round(float(abs(v - px[t]).mean()), 2) for t in ("off", "dots") if t in px}
    print("DIFFERS", json.dumps(r["differs"], indent = 1), flush = True)
try: differences()
except Exception as e: print("differences", repr(e)[:300])
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
