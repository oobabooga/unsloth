#!/usr/bin/env python3
"""Probe R21e: Studio pictures when Windows refuses the library Triton compiles (simulated inside Studio's process).
C = head, library allowed; P = head, refused; T = base, refused (what users have today). New server per arm, default settings, no stored results shared."""
import argparse, hashlib, json, os, re, secrets, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r21e"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = 100; r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r21e"; tmp.mkdir(parents = True, exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
MODELS = {"klein": ("black-forest-labs/FLUX.2-klein-4B", dict(steps = 4, guidance = 1.0)), "zimage": ("Tongyi-MAI/Z-Image-Turbo", dict(steps = 8, guidance = 0.0))}
PROMPTS = ["a neon-lit ramen shop in a rainy Tokyo alley at night, reflections on wet pavement", "macro photograph of a honeybee on a sunflower, visible pollen grains",
           "a red vintage pickup truck parked beside a wheat field, clear blue sky, film photograph", "a tabby cat sleeping on a stack of laundry in a sunlit bedroom, photorealistic",
           "a lighthouse on a cliff in a storm, oil painting with thick brush strokes", "a glass chess set on a marble table, one king fallen, strong window light"]
KEEP = re.compile(r"R21E|Smart App Control|Triton cannot|without that file|int8_gemm|int8_attention|torch.compile failed|loaded|race", re.I)


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
    else: srv.terminate()
    try: srv.wait(60)
    except Exception: srv.kill()


def serve(n, model, arm, be, pics):
    from studio_client import StudioClient, decode_png
    repo, shape = MODELS[model]; x = {"n": n, "model": model, "arm": arm, "s": [], "hash": []}; r["runs"].append(x); tag = f"{n}_{model}_{arm}"; lp = tmp / f"server_{tag}.log"; home = tmp / f"home_{tag}"; home.mkdir(exist_ok = True); pw = "r21e-" + secrets.token_hex(8)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), UNSLOTH_STUDIO_PASSWORD = pw, UNSLOTH_STUDIO_HOME = str(home), TRITON_CACHE_DIR = str(home / "triton"))
    start = [] if arm in "DC" else [str(H / "start_refused.py")]
    srv = subprocess.Popen([sys.executable, *start, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(10); t = time.time(); c.images_load(repo, timeout = 3600, poll = 0.3); x["load_s"] = round(time.time() - t, 1)
        st = c.images_status(); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_mode", "speed_optims", "transformer_quant", "attention_backend")}; save()
        for i in range(pics):
            k = i % len(PROMPTS); t = time.time(); m = c.images_generate(PROMPTS[k], width = 1024, height = 1024, seed = 3001 + k, batch_size = 1, **shape)["images"][0]; x["s"].append(round(time.time() - t, 2))
            im = decode_png(c.get(m["url"], raw = True) if m.get("url") else c.images_file(m["id"])).convert("RGB"); x["hash"].append(hashlib.sha256(im.tobytes()).hexdigest()[:12])
            if i in (1, 2): im.save(out.with_name(f"{tag}_{i}.png"))
            save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l]; x["events"] = [l[:400] for l in L if KEEP.search(l)][:60]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps(x)[:4000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "_start_driver" in (d / "core/_triton_guard.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}
        for n, (model, arm, pics) in enumerate([("klein", "D", 1), ("klein", "C", 8), ("klein", "P", 8), ("klein", "T", 8), ("klein", "P", 8), ("klein", "C", 8), ("zimage", "D", 1), ("zimage", "C", 5), ("zimage", "P", 5), ("zimage", "T", 5)]):
            if (time.time() - T0) / 60 > LIM: r["cut"] = n; break
            serve(n, model, arm, base if arm == "T" else head, pics)
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
