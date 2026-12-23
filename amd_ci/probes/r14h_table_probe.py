#!/usr/bin/env python3
"""Probe: Ideogram 4 nf4 (public weights, no token) loaded and rendered twice through this checkout's own Studio server."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path

H = Path(__file__).resolve().parent / "r14h"; sys.path.insert(0, str(H))
REPO = "unsloth/ideogram-4-nf4-diffusers"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); be = Path(a.checkout).resolve() / "studio" / "backend"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r14h"; tmp.mkdir(parents = True, exist_ok = True); r = {"state": a.state}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    code = """import torch, bitsandbytes as bnb
torch.manual_seed(0); w = torch.randn(256, 256); l = bnb.nn.Linear4bit(256, 256, bias = False, compute_dtype = torch.bfloat16, quant_type = 'nf4'); l.weight = bnb.nn.Params4bit(w, requires_grad = False, quant_type = 'nf4'); l = l.to('cuda'); x = torch.randn(8, 256)
d = bnb.functional.dequantize_4bit(l.weight.data, l.weight.quant_state).float().cpu(); y = l(x.cuda().bfloat16()).float().cpu(); z = x @ d.t(); print('BNB', bnb.__version__, 'weight err', float((d - w).norm() / w.norm()), 'matmul err', float((y - z).norm() / z.norm()))"""
    q = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600); r["bnb_rc"] = q.returncode; r["bnb"] = (q.stdout[-600:] + q.stderr[-1200:])
    q = subprocess.run([sys.executable, "-c", f"from huggingface_hub import snapshot_download as s\nimport time\nfor i in range(6):\n    try: print(s({REPO!r}, token = False)); break\n    except Exception as e: print(repr(e)[:300]); time.sleep(20)\nelse: raise SystemExit(3)"], env = env, capture_output = True, text = True, timeout = 5400)
    r["fetch_rc"] = q.returncode; r["fetch"] = q.stdout[-400:]
    home = tmp / f"home_{a.state}"; home.mkdir(exist_ok = True); pw = "r14h-" + secrets.token_hex(8)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env.update(UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw, PYTHONPATH = str(be)); lp = tmp / f"server_{a.state}.log"
    srv = subprocess.Popen([sys.executable, str(be / "run.py"), "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = env, stdout = open(lp, "w"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        from studio_client import StudioClient
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 5400)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); t = time.time(); c.post("/api/inference/images/load", {"model_path": REPO, "model_kind": "pipeline"}, timeout = 900)
        while True:
            if srv.poll() is not None: r["load"] = f"server ended {srv.returncode}"; break
            g = c.get("/api/inference/images/load-progress") or {}
            if g.get("phase") == "error" or g.get("error"): r["load"] = "error"; r["load_error"] = str(g.get("error"))[:600]; break
            st = c.get("/api/inference/images/status") or {}
            if st.get("loaded") and g.get("phase") in ("ready", None, "done", "idle"): r["load"] = "ok"; r["status"] = {k: st.get(k) for k in ("offload_policy", "memory_mode", "dtype", "speed_mode")}; break
            if time.time() - t > 2400: r["load"] = "timeout"; break
            time.sleep(1)
        r["load_s"] = round(time.time() - t, 1); caps = json.loads((H / "prompts_json.json").read_text(encoding = "utf-8"))
        for i, prompt in ((i, caps[i] if isinstance(caps[i], str) else json.dumps(caps[i])) for i in ((0, 2, 5, 7, 1) if r["load"] == "ok" else ())):
            t = time.time()
            try:
                img = c.post("/api/inference/images/generate", {"prompt": prompt, "width": 1024, "height": 1024, "steps": 20, "seed": 42}, timeout = 4000)["images"][0]
                data = c.get(img["url"], raw = True) if img.get("url") else base64.b64decode(img["b64"])
                from PIL import Image, ImageStat
                im = Image.open(io.BytesIO(data)).convert("RGB"); im.save(out.with_name(f"{a.state}_{i}.jpg"), quality = 90)
                r[f"render{i}"] = {"s": round(time.time() - t, 1), "md5": hashlib.md5(im.tobytes()).hexdigest(), "std": ImageStat.Stat(im).stddev}
            except Exception as e: r[f"render{i}"] = {"error": str(getattr(e, "detail", e))[:500]}
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(srv.pid, sig); srv.wait(40); break
            except Exception: pass
        r["log"] = [x[:400] for x in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if re.search(r"ideogram|meta tensor|diffusion\.loaded|Error|refus", x, re.I) and "assword" not in x][:40]
except Exception as e:
    r["error"] = repr(e)[:800]
out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); print(json.dumps({k: v for k, v in r.items() if k != "log"})[:3000])
