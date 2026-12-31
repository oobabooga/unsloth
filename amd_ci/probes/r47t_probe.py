#!/usr/bin/env python3
"""A white logo as a reference picture: the same edit with the picture the page sent before and the one it sends now."""
import argparse, base64, hashlib, io, json, os, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r47t"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--seeds", default = "11+12+13"); p.add_argument("--limit", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "pics": {}}; mins = lambda: (time.time() - T0) / 60
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r47t"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r47t-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
REPO = "unsloth/FLUX.2-klein-4B"; PARTS = ["model_index.json", "transformer/*", "text_encoder/*", "vae/*", "tokenizer/*", "scheduler/*"]
SHIRT = "a plain navy blue cotton t-shirt lying flat on a light wooden floor, seen from above, product photograph"
PUT = "Print the logo from the second picture on the chest of the t-shirt. Keep everything else the same."
url = lambda raw: ("data:image/png;base64," if raw[:4] == b"\x89PNG" else "data:image/jpeg;base64,") + base64.b64encode(raw).decode()


def end(srv):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); return
        except Exception: pass


def draw(c, name, prompt, seed, **f):
    v = r["pics"][name] = {}; t = time.time()
    try:
        if mins() > a.limit: raise RuntimeError("time limit")
        g = c.images_generate(prompt, timeout = 3000, seed = seed, width = 1024, height = 1024, steps = 4, guidance = 1.0, **f)["images"][0]; raw = c.images_file(g["id"]); v.update(s = round(time.time() - t, 1), sha = hashlib.sha256(raw).hexdigest()[:12]); out.with_name(f"{name}.png").write_bytes(raw)
        from PIL import Image
        v["pixels"] = hashlib.sha256(Image.open(io.BytesIO(raw)).convert("RGB").tobytes()).hexdigest()[:12]
    except Exception as ex: v["error"] = str(getattr(ex, "detail", ex))[:700]; raw = None
    print(name, v, flush = True); save(); return raw


try:
    if a.state == "head":
        from studio_client import StudioClient
        be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; lp = tmp / "server.log"
        q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", REPO, "--allow", *PARTS, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); print("fetch", q.returncode, (q.stdout + q.stderr)[-300:], flush = True)
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = str(be)), stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(8); c.images_load(REPO, model_kind = "pipeline", timeout = 5400, poll = 0.5); s = c.images_status(); r["load"] = {k: s.get(k) for k in ("engine", "device", "dtype", "transformer_quant", "repo_id", "workflows")}; print(r["load"], flush = True)
            if "reference" not in str(r["load"]["workflows"]): raise RuntimeError(f"no edits: {r['load']}")
            shirt = draw(c, "shirt", SHIRT, 3); pic = {f.stem: f.read_bytes() for f in sorted((H / "in").iterdir())}; seeds = [int(n) for n in a.seeds.split("+")]
            if not shirt: raise RuntimeError("no first picture")
            arms = lambda n: ("before", "after") if n % 2 else ("after", "before")
            for n, seed in enumerate(seeds, 1):
                for logo in ("star", "circle", "dark"):
                    for arm in arms(n):
                        if logo != "dark" or n == 1: draw(c, f"ref_{logo}_{arm}_{seed}", PUT, seed, workflow = "reference", init_image = url(shirt), reference_images = [url(pic[f"ref_{logo}_{arm}"])])
                if n < 3:
                    for arm in arms(n): draw(c, f"open_star_{arm}_{seed}", "Make the star shiny gold.", seed, workflow = "reference", init_image = url(pic[f"open_star_{arm}"]))
        finally: end(srv); L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]; r["log_tail"] = [l[:300] for l in L][-60:]; save()
except Exception as e: r["error"] = repr(getattr(e, "detail", e))[:800]
r["min"] = round(mins(), 1); r["done"] = True; save(); print("done", r["min"], "min", r.get("error"))
