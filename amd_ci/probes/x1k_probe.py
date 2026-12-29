#!/usr/bin/env python3
"""Krea-2 pictures of one Studio server with INT8 attention (Auto) and with the 16-bit one (int8_attention off).
--plan words joined by commas: MODEL-WEIGHTS-ARM; MODEL raw|turbo, WEIGHTS auto|bf16, ARM a (Auto) | o (off) | p (off once more)."""
import argparse, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "x1k"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "turbo-bf16-o,turbo-bf16-a"); p.add_argument("--prompts", type = int, default = 4); p.add_argument("--seeds", type = int, default = 2); p.add_argument("--raw-steps", type = int, default = 28); p.add_argument("--limit-min", type = float, default = 40); p.add_argument("--side", type = int, default = 1024); p.add_argument("--spoil", action = "store_true"); p.add_argument("--port", type = int, default = 18947); p.add_argument("--raw", default = "unsloth/Krea-2-Raw"); p.add_argument("--turbo", default = "unsloth/Krea-2-Turbo"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); R = {"state": a.state, "plan": a.plan, "runs": []}
save = lambda: out.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); save(); left = lambda: T0 + 60 * a.limit_min - time.time()
if a.state != "head": sys.exit(0)
PROMPTS = ["a street market in Lisbon after rain, a woman in a yellow coat chooses oranges, reflections on the cobblestones", "a hand-painted shop sign that says FRESH BREAD above a small bakery door, morning light", "a red fox asleep on moss in an old forest, soft mist, close view of its fur", "a glass teapot with green tea on a wooden table beside three white cups and a folded blue napkin"]
W = Path(tempfile.mkdtemp(prefix = "x1k_", dir = os.environ.get("RUNNER_TEMP"))); ART = out.parent / "x1k_pictures"; ART.mkdir(exist_ok = True); LOG = out.parent / "x1k_server.log"
import hubpin; HUB = hubpin.start(); be = Path(os.path.abspath(a.checkout)) / "studio/backend"; TOK = None


def call(method, path, body = None, timeout = 60, raw = False, again = True):
    global TOK
    q = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", method = method, data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {TOK}"} if TOK else {})})
    try:
        with urllib.request.urlopen(q, timeout = timeout) as f: b = f.read(); return b if raw else json.loads(b or b"null")
    except urllib.error.HTTPError as e:
        text = e.read()[:500]
        if e.code == 401 and again and TOK:  # a login lasts one hour
            TOK = None; TOK = call("POST", "/api/auth/login", {"username": "unsloth", "password": "a-long-enough-1"}, again = False)["access_token"]; return call(method, path, body, timeout, raw, False)
        raise RuntimeError(f"{path}: HTTP {e.code} {text}") from None


def picture(prompt, seed, steps, guidance, file):
    """(seconds in all, seconds per step between the first and the last one)"""
    marks, stop = {}, threading.Event()
    def watch():
        while not stop.wait(0.1):
            try: g = call("GET", "/api/inference/images/generate-progress", timeout = 10)
            except Exception: continue
            if g.get("active") and g.get("step"): marks.setdefault(int(g["step"]), time.time())
    w = threading.Thread(target = watch, daemon = True); w.start(); t = time.time()
    got = call("POST", "/api/inference/images/generate", {"prompt": prompt, "seed": seed, "steps": steps, "width": a.side, "height": a.side, **({"guidance": guidance} if guidance else {})}, timeout = max(60, left()))
    wall = time.time() - t; stop.set(); w.join()
    if file: file.write_bytes(call("GET", f"/api/inference/images/gallery/{got['images'][0]['id']}/file", raw = True))
    lo, hi = min(marks, default = 0), max(marks, default = 0)
    return round(wall, 2), round((marks[hi] - marks[lo]) / (hi - lo), 3) if hi > lo else None


env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "API_KEY", "SECRET", "PASSWORD")) and k != "VIRTUAL_ENV"}
env.update(UNSLOTH_STUDIO_HOME = str(W / "home"), HF_HOME = str(W / "hf"), HF_HUB_CACHE = str(W / "hf/hub"), HF_XET_CACHE = str(W / "hf/xet"), HF_ASSETS_CACHE = str(W / "hf/assets"), HF_ENDPOINT = HUB, HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(be), str(be.parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])]))
(W / "home").mkdir(); f = open(LOG, "w", encoding = "utf-8"); q = subprocess.Popen([sys.executable, str(be / "run.py"), "--api-only", "--host", "127.0.0.1", "--port", str(a.port)], cwd = W, env = env, stdin = subprocess.DEVNULL, stdout = f, stderr = subprocess.STDOUT, start_new_session = True)
try:
    while True:
        try: call("GET", "/api/health", timeout = 5); break
        except Exception:
            if q.poll() is not None or time.time() - T0 > 300: raise RuntimeError("server did not start: " + LOG.read_text(errors = "replace")[-1500:])
            time.sleep(0.5)
    pw = next((W / "home").rglob(".bootstrap_password")).read_text().strip(); TOK = call("POST", "/api/auth/login", {"username": "unsloth", "password": pw})["access_token"]; TOK = call("POST", "/api/auth/change-password", {"current_password": pw, "new_password": "a-long-enough-1"})["access_token"]
    last = None
    for word in a.plan.split(","):
        TOK = None; TOK = call("POST", "/api/auth/login", {"username": "unsloth", "password": "a-long-enough-1"})["access_token"]  # one hour
        model, weights, arm = word.split("-"); x = {"name": word, "pictures": []}; R["runs"].append(x); steps, guidance = (a.raw_steps, 3.5) if model == "raw" else (8, None)
        at = 0
        try:
            if left() < 720: raise RuntimeError("no time left")
            if last and last != model: shutil.rmtree(W / "hf", ignore_errors = True)
            last = model; at = LOG.stat().st_size; t = time.time(); call("POST", "/api/inference/images/load", {"model_path": getattr(a, model), **({"transformer_quant": "none"} if weights == "bf16" else {}), **({} if arm == "a" else {"int8_attention": "off"})}, timeout = 300)
            while True:
                g = call("GET", "/api/inference/images/load-progress")
                if g.get("phase") == "ready": break
                if g.get("phase") == "error" or left() < 60: raise RuntimeError("load: " + str(g)[:600])
                time.sleep(1)
            x["load_s"] = round(time.time() - t, 1); print(word, "loaded", x["load_s"], flush = True); picture(PROMPTS[0], 1, 4, guidance, None); picture(PROMPTS[0], 2, steps, guidance, None)
            if a.spoil: TOK += "x"  # as after one hour
            for s in range(a.seeds):
                for n, text in enumerate(PROMPTS[: a.prompts]):
                    if left() < 240: raise RuntimeError(f"no time left after {len(x['pictures'])} pictures")
                    x["pictures"].append([n, s, *picture(text, 100 + s, steps, guidance, ART / f"{word}_{n}_{s}.png")]); print(word, x["pictures"][-1], flush = True); save()
        except Exception as e: x["error"] = f"{type(e).__name__}: {e}"[:900]; print(word, x["error"], flush = True)
        try: s = call("GET", "/api/inference/images/status"); x["status"] = {k: v for k, v in s.items() if re.search("attention|quant|dtype|optim|offload|compile|resolved", k)}
        except Exception as e: x["status"] = str(e)[:300]
        text = LOG.read_text(encoding = "utf-8", errors = "replace")[at:]; x["log"] = [l[-260:] for l in text.splitlines() if "int8_attention" in l or "diffusion.loaded" in l][:12]
        for i, k in ((3, "step_s"), (2, "wall_s")):
            v = sorted(z[i] for z in x["pictures"] if z[i]); x[k] = v[len(v) // 2] if v else None
        x["routes"] = json.dumps(((x["status"].get("resolved") or {}).get("int8_attention")) if isinstance(x["status"], dict) else None)[:300]; save()
except Exception: R["error"] = traceback.format_exc()[-2500:]; print(R["error"], flush = True)
finally:
    try: os.killpg(q.pid, signal.SIGKILL)
    except ProcessLookupError: pass
    q.wait(); f.close(); shutil.rmtree(W, ignore_errors = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); print("done", R["min"], "min", flush = True)
