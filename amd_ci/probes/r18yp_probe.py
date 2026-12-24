#!/usr/bin/env python3
"""Probe R18y: 16-bit image models whose compile waits for picture 3. The head state runs warm, M T P P T M (M = base checkout, T = head without early padding, P = head), a new
server each, three pictures with one prompt and seed. The base state only names the card."""
import argparse, base64, datetime, hashlib, io, json, os, re, secrets, signal, socket, statistics, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r18y"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
MODELS = {"klein4b": ("black-forest-labs/FLUX.2-klein-4B", 4), "klein9b": ("unsloth/FLUX.2-klein-9B", 4), "klein3base": ("unsloth/flux-3-image-klein-base", 10)}
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--limit-min", type = float, default = 130)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); tmp = Path(os.environ.get("R18Y_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r18y"; tmp.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "runs": []}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
ts = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")


def stop(srv):
    try:
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(40)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL) if not WIN else srv.kill()
        except Exception: pass


def timing(txt):
    """Per picture: median step, last step to picture done (decode and save), and what the log says of the tables."""
    pics, cur, ev = [], [], []
    for l in txt.splitlines():
        if not l.startswith("{"): continue
        try: j = json.loads(l)
        except Exception: continue
        e = str(j.get("event", ""))
        if re.search(r"rocm_tunableop|rocm_miopen_db|diffusion\.speed|weight_pitch|speed_mode|diffusion\.loaded", e): ev.append(f"[{len(pics)}] " + e[:330])
        if e.startswith("image_generation_progress") and j.get("step") is not None: cur.append((j["step"], ts(j["timestamp"])))
        if e.startswith("diffusion.generated"):
            first = {}
            for s, t in cur: first.setdefault(s, t)
            t = sorted(first.values()); d = [y - x for x, y in zip(t, t[1:])]; pics.append({"steps": [round(x, 3) for x in d], "after_last": round(ts(j["timestamp"]) - t[-1], 2) if t else None}); cur = []
    return pics, ev


def serve(model, arm, n, be, prompt = "a red fox sitting in fresh snow at sunrise, photo"):
    from studio_client import StudioClient
    repo, steps = MODELS[model]; x = {"model": model, "arm": arm, "n": n}; r["runs"].append(x); home = tmp / f"home_{model}"; new = not home.exists(); home.mkdir(exist_ok = True)
    pwf = tmp / f"pw_{model}"; pw = "r18y-" + secrets.token_hex(8) if new else pwf.read_text(); pwf.write_text(pw)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, **({"UNSLOTH_DIFFUSION_ROCM_WEIGHT_PITCH": "0"} if arm == "T" else {"R18Y_OOM": "1"} if arm == "O" else {}), UNSLOTH_STUDIO_HOME = str(home), PYTHONPATH = str(be), **({"UNSLOTH_STUDIO_PASSWORD": pw} if new else {})); lp = tmp / f"server_{model}_{n}_{arm}.log"
    srv = subprocess.Popen([sys.executable, str(H / "launch.py"), str(be / "run.py"), "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(12); t = time.time(); st = c.images_load(repo, model_kind = "pipeline", timeout = 2400, poll = 0.2); x["load_s"] = round(time.time() - t, 2)
        x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_mode", "transformer_quant", "attention_backend")}; x["pics"] = []
        for i in range(3):
            t = time.time(); img = c.post("/api/inference/images/generate", {"prompt": prompt, "width": 1024, "height": 1024, "steps": steps, "seed": 42}, timeout = 3000)["images"][0]; dt = time.time() - t
            data = c.get(img["url"], raw = True) if img.get("url") else base64.b64decode(img["b64"])
            from PIL import Image
            im = Image.open(io.BytesIO(data)).convert("RGB"); x["pics"].append({"s": round(dt, 2), "md5": hashlib.md5(im.tobytes()).hexdigest()[:12]})
            time.sleep(0.6); seen = [list(map(int, l.split()[1:5])) for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if re.match(r"R18Y_PEAK( \d+){4}$", l)]
            x["pics"][-1]["mib"] = seen[-1] if seen else None   # allocated, reserved, highest allocated / reserved so far
            if n in (1, 2, 3): im.save(out.with_name(f"{model}_{arm}_{i + 1}.png"))
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:500]
    finally:
        time.sleep(1); stop(srv); txt = lp.read_text(encoding = "utf-8", errors = "replace"); pics, x["events"] = timing(txt)
        for q, d in zip(x.get("pics", []), pics): q.update(d)
        x["pad"] = [json.loads(l[9:]) for l in txt.splitlines() if l.startswith("R18Y_PAD {")]; x["oom_lines"] = [l[:300] for l in txt.splitlines() if "out of memory" in l.lower()][:4]
        if x.get("error"): x["log_tail"] = [l[:300] for l in txt.splitlines() if "assword" not in l][-12:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "events"})[:900], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["arms"] = {"A": "deferred = speed_deferred,\n                            cache_active" in (base / "core/inference/diffusion.py").read_text(encoding = "utf-8"), "B": "deferred = speed_deferred,\n                            cache_active" in (head / "core/inference/diffusion.py").read_text(encoding = "utf-8")}
        for m in os.environ.get("R18Y_MODELS", "klein3base,klein4b,klein9b").split(","):
            if (time.time() - T0) / 60 > a.limit_min - 25: r["runs"].append({"model": m, "error": "not started, time"}); continue
            q = subprocess.run([sys.executable, "-c", f"from huggingface_hub import snapshot_download as s\nimport time\nfor i in range(6):\n    try: print(s({MODELS[m][0]!r}, token = False, ignore_patterns = ['flux*.safetensors', '*.gguf', '*.jpg', '*.png'])); break\n    except Exception as e: print(repr(e)[:300]); time.sleep(20)\nelse: raise SystemExit(3)"], env = env, capture_output = True, text = True, timeout = 5400)
            r.setdefault("fetch", {})[m] = [q.returncode, q.stdout[-200:]]
            for n, arm in enumerate(os.environ.get("R18Y_ORDER", "PMTPPTMO")):   # number 0 fills the caches and does not count
                serve(m, arm, n, base if arm == "M" else head)
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
