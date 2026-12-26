#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: Qwen-Image-2.1 and Krea-2 Raw at full steps, at 8 steps, and at 8 steps with a speed LoRA that also changes norms or biases (H = the change, B = merge base, which refuses the file)."""
import argparse, hashlib, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r30w"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "QH,KH,QB,KB,IH")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R30W_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r30w"; tmp.mkdir(parents = True, exist_ok = True); pw = "r30w-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
P = ["A red fox sits in fresh snow at the edge of a pine forest in the morning light, detailed fur, photograph.",
     "A small bookshop window at night with a wooden sign that says \"OPEN LATE\", warm light, rain on the street."]
QL = "Comfy-Org/Qwen-Image-2.1:loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"; KL = "Comfy-Org/Krea-2:loras/krea2_turbo_lora_rank_64_bf16.safetensors"
MODEL = {"Q": ("unsloth/Qwen-Image-2.1-GGUF", dict(gguf_filename = "qwen-image-2.1-Q4_K_M.gguf")), "K": ("vantagewithai/Krea-2-Raw-GGUF", dict(gguf_filename = "krea2_raw-Q4_K_M.gguf", family_override = "krea-2")), "I": ("Qwen/Qwen-Image-2.1", dict(transformer_quant = "int8", loras = [{"id": QL, "weight": 1}]))}
LORA = {"Q": QL, "K": KL, "I": QL}; FULL = {"Q": (None, None), "K": (52, 3.5)}
# picture = (prompt, steps, guidance, LoRA strength or None, tag)
PLAN = {"QH": [(0, 8, 1.0, None, "plain8"), (0, *FULL["Q"], None, "full"), (1, *FULL["Q"], None, "full"), (0, 8, 1.0, 1, "lora8"), (1, 8, 1.0, 1, "lora8"), (0, 8, 1.0, 0.5, "half8"), (0, 8, 1.0, 1, "again8"), (0, 8, 1.0, 0, "zero8")],
        "KH": [(0, 8, 0.0, None, "plain8"), (0, *FULL["K"], None, "full"), (1, *FULL["K"], None, "full"), (0, 8, 0.0, 1, "lora8"), (1, 8, 0.0, 1, "lora8"), (0, 8, 0.0, 0.5, "half8"), (0, 8, 0.0, 1, "again8"), (0, 8, 0.0, 0, "zero8")],
        "QB": [(0, 8, 1.0, 1, "refused")], "KB": [(0, 8, 0.0, 1, "refused")],
        "IH": [(0, 8, 1.0, 1, "lora8"), (1, 8, 1.0, 1, "lora8"), (0, 8, 1.0, 0, "zero8"), (0, 8, 1.0, 1, "again8")]}


def picture(c, x, i, steps, g, w, tag):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    from PIL import Image
    k = {"p": i, "tag": tag, "asked": [steps, g, w]}; x["clips"].append(k); t = time.time(); f = {"loras": [{"id": LORA[x["arm"][0]], "weight": w}]} if w else {}
    try: r0 = c.images_generate(P[i], timeout = 3000, width = 1024, height = 1024, seed = 4242 + i, steps = steps, guidance = g, **f)
    except Exception as ex:
        k["refused"] = str(getattr(ex, "detail", ex))[:500]; print(x["arm"], json.dumps(k), flush = True); save()
        if tag != "refused": raise
        return
    k["s"] = round(time.time() - t, 2); im = r0["images"][0]; b = c.images_file(im["id"]); o = out.with_name(f"{x['arm']}_p{i}_{tag}.png"); o.write_bytes(b); z = Image.open(o).convert("RGB")
    k.update(file = o.name, recorded = {q: im.get(q) for q in ("steps", "guidance", "width", "height")}, px = hashlib.sha256(z.tobytes()).hexdigest()[:16]); print(x["arm"], json.dumps(k), flush = True); save()


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(200)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw)
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); repo, f = MODEL[arm[0]]; c.images_load(repo, timeout = 3000, poll = 0.3, **f); st = c.images_status()
        x["load"] = {"s": round(time.time() - t, 2), "status": {k: z for k, z in st.items() if k in ("repo_id", "family", "gguf_filename", "base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_optims", "defaults", "device")}}; print(arm, json.dumps(x["load"])[:1300], flush = True); save()
        for spec in PLAN[arm]: picture(c, x, *spec)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); x["events"] = [l[:300] for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "lora" in l.lower() and "GET" not in l][:60] if lp.exists() else []; L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    from importlib.metadata import version
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["versions"] = {}
    for n in ("diffusers", "transformers", "torchao", "peft"):
        try: r["versions"][n] = version(n)
        except Exception as e: r["versions"][n] = repr(e)[:80]
    print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: (z / "core/inference/diffusion_lora_changes.py").exists() for k, z in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        for arm in a.order.split(","): serve(arm, base if arm[1] == "B" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
