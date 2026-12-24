#!/usr/bin/env python3
"""16-bit pictures of Z-Image-Turbo through Studio, 8 prompts, seed 42, starting noise from NumPy (same on every card): the reference for its 4-bit files."""
import argparse, hashlib, io, json, os, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "zref"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "pics": {}}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
P = ["a red fox walking through a birch forest in autumn", "a steam train crossing a stone bridge", "a lighthouse on a cliff at night with a full moon", "a bowl of ramen with a boiled egg on a wooden table",
     "a hot air balloon festival over green hills", "a robot watering sunflowers in a garden", "an old sailing ship in a storm", "a market street in the rain with yellow umbrellas"]
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "zref"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "zref-" + secrets.token_hex(8); lp = tmp / "server.log"
def main():
    from studio_client import StudioClient
    from PIL import Image
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
    env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw, PYTHONPATH = str(be))
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, str(H / "same_noise.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = env, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); c.images_load(model_path = "Tongyi-MAI/Z-Image-Turbo", transformer_quant = "none", text_encoder_quant = "none", timeout = 3600); s = c.images_status()
        r["load"] = {k: s.get(k) for k in ("loaded", "device", "dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "attention_backend", "generation_defaults")}; print(json.dumps(r["load"]), flush = True)
        for i, t in enumerate(P):
            t0 = time.time(); g = c.images_generate(t, width = 1024, height = 1024, seed = 42, steps = 8, guidance = 0.0, timeout = 2400)["images"][0]; d = c.images_file(g["id"]); out.with_name(f"ref_q{i}.png").write_bytes(d)
            r["pics"][f"q{i}"] = {"s": round(time.time() - t0, 1), "px": hashlib.sha256(Image.open(io.BytesIO(d)).convert("RGB").tobytes()).hexdigest()[:16]}; print(i, r["pics"][f"q{i}"], flush = True); save()
    finally:
        try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
        except Exception: pass
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        r["noise"] = sorted({l.strip() for l in L if "SAMENOISE" in l}); r["events"] = [l[:400] for l in L if "diffusion.loaded" in l or "transformer_quant" in l or "Traceback" in l][:20]
try:
    if a.state == "head": main()
except Exception as e: r["error"] = repr(e)[:900]
save(); print("done", r.get("error"), r.get("noise"))
