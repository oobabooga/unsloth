#!/usr/bin/env python3
"""Radeon 8060S: a chat with Gemma 4, the model unloaded and loaded again as for a picture, the next message. Main's tree against the patched one, never-stopped server beside them; each arm in a process of its own."""
import argparse, json, os, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "r33n"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--lim", type = float, default = 45); p.add_argument("--local", default = ""); p.add_argument("--plan", default = "all")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r33n"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r33n"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); base = Path(os.environ.get("R33N_BASE") or head.parent / "base")
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_STUDIO_HOME = str(tmp / "home"), UNSLOTH_DISABLE_AUTO_UPDATES = "1")
TAG = "b13683-mix-c46bd51"; URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-rocm-gfx1151.tar.gz"
def run(name, tree, gguf, tokens, arm, extra = {}):
    if (time.time() - T0) / 60 > a.lim: r["runs"].append({"name": name, "cut": True}); save(); return
    t = time.time(); print("==", name, round((t - T0) / 60, 1), "min", flush = True)
    try: q = subprocess.run([sys.executable, str(H / "bench.py"), str(tree), str(gguf), str(tokens), arm, "40960" if not a.local else "8192", name], env = {**env, **extra}, capture_output = True, text = True, errors = "replace", timeout = 900); rc, s = q.returncode, q.stdout + "\n" + q.stderr
    except subprocess.TimeoutExpired as e: rc, s = "time limit", str(e.stdout)[-3000:]
    (O / f"{name}.log").write_text(s, encoding = "utf-8"); got = [json.loads(l[5:]) for l in s.splitlines() if l.startswith("R33N ")]; x = {"name": name, "rc": rc, "s": round(time.time() - t, 1), **(got[-1] if got else {"error": s[-1500:]})}; r["runs"].append(x); save()
    n = x.get("next") or {}; print(json.dumps({k: x.get(k) for k in ("rc", "s", "load_s", "prompt_rate", "rule_skips", "checkpoint_bytes", "kv_estimate", "file_bytes", "save_s", "reload_s", "restore_s", "answer_sha", "same_twice", "answer", "mtp", "slots", "error")} | {"next": n, "first": (x.get("turns") or [None])[0]}), flush = True)
try:
    if a.local: srv, models = Path(os.environ["SRV"]), [("gemma3", a.local, None, (2000, 500))]
    else:
        f = tmp / "llama.tar.gz"; urllib.request.urlretrieve(URL, f); (tmp / "llama").mkdir(exist_ok = True); tarfile.open(f).extractall(tmp / "llama"); srv = next((tmp / "llama").rglob("llama-server"))
        env["HF_ENDPOINT"] = hubpin.start(); q = subprocess.run([sys.executable, "-c", "from huggingface_hub import hf_hub_download as d; import sys\nfor r, f in (x.split('|') for x in sys.argv[1:]): print('GOT', d(r, f))", "unsloth/gemma-4-E4B-it-GGUF|gemma-4-E4B-it-Q4_K_M.gguf", "unsloth/gemma-4-E4B-it-GGUF|mmproj-F16.gguf", "unsloth/gemma-4-26B-A4B-it-GGUF|gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf"], env = env, capture_output = True, text = True, timeout = 1800)
        got = [l[4:] for l in q.stdout.splitlines() if l.startswith("GOT ")]; assert len(got) == 3, (q.stdout + q.stderr)[-1500:]; env["HF_HUB_OFFLINE"] = "1"; models = [("E4B", got[0], got[1], (8000, 1000, 30000)), ("26B", got[2], None, (8000, 1000, 30000))]
    env["LLAMA_SERVER_PATH"] = str(srv); r["fetch_min"] = round((time.time() - T0) / 60, 1); print("fetched", r["fetch_min"], "min", flush = True)
    if a.plan == "check":
        for (m, gguf, mm, _), n in ((models[0], 30000 if not a.local else 2000), (models[-1], 30000 if not a.local else 2000)):
            for arm, tree, how, more in (("live", base, "live", {}), ("fresh", base, "swap", {}), ("restored", head, "swap", {"FORCE_SAVE": "1"}), ("fresh_small_batches", base, "swap", {"INTENT": json.dumps({"n_ubatch": 256, **json.loads(env.get("INTENT") or "{}")})}), ("live_small_batches", base, "live", {"INTENT": json.dumps({"n_ubatch": 256, **json.loads(env.get("INTENT") or "{}")})})): run(f"{m}_{n}_{arm}", tree, gguf, n, how, {"QA": "1", **more})
            if a.local: break
    ARMS = (("live", base, "live"), ("main1", base, "swap"), ("patch1", head, "swap"), ("main2", base, "swap"), ("patch2", head, "swap"))
    todo = [] if a.plan == "check" else [(m, n, x) for k in range(3) for m in models for n in m[3][k : k + 1] for x in ARMS]
    for (m, gguf, mm, _), n, (arm, tree, how) in todo: run(f"{m}_{n}_{arm}", tree, gguf, n, how, {"FORCE_SAVE": "1"} if tree is head else {})
    if not a.local:
        for arm, tree, how in ARMS[:3]: run(f"E4B_photo_{arm}", tree, models[0][1], 1000, how, {"FORCE_SAVE": "1", "PICTURE": str(H / "photo.jpg"), "INTENT": json.dumps({"mmproj_path": models[0][2], "is_vision": True})})
except Exception as e: r["error"] = repr(e)[:1500]; print("ERROR", r["error"], flush = True)
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
