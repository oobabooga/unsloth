#!/usr/bin/env python3
"""Does a small chat model start a clip on the chat's picture by itself? Studio's own chat route, tools and system text; the render itself is answered at once."""
import argparse, base64, json, os, secrets, signal, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "r48y"; sys.path.insert(0, str(H)); import asks, hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--lim", type = float, default = 60); p.add_argument("--seeds", type = int, default = 3); p.add_argument("--main", type = int, default = 1); p.add_argument("--only", type = int, default = 99)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r48y"; tmp.mkdir(parents = True, exist_ok = True); pw = "r48y-" + secrets.token_hex(8); O = out.parent / "r48y"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); TREE = {"main": head.parent / "base", "head": head}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
TAG = "b13683-mix-c46bd51"; URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-rocm-gfx1151.tar.gz"
MODELS = json.loads(os.environ.get("R48Y_MODELS") or '[["unsloth/Qwen3.5-4B-GGUF", "UD-Q4_K_XL"], ["unsloth/gemma-4-E2B-it-GGUF", "UD-Q4_K_XL"], ["unsloth/gemma-4-E4B-it-GGUF", "UD-Q4_K_XL"]]'); photo = lambda i: "data:image/jpeg;base64," + base64.b64encode((H / f"p{i}.jpg").read_bytes()).decode()
TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image", "generate_image", "generate_video", "update_todos", "connect_app"]


def ask(c, messages, seed, name):
    k = {"calls": [], "text": ""}; t = time.time(); body = {"model": "default", "messages": messages, "stream": True, "stream_options": {"include_usage": True}, "enable_tools": True, "enabled_tools": TOOLS, "image_generator": "black-forest-labs/FLUX.3-image-klein", "run_tools_locally": True, "nudge_tool_calls": False, "max_tool_calls_per_message": 4, "max_tokens": 3000, "seed": seed, "session_id": name, "cancel_id": name}
    try:
        with urllib.request.urlopen(urllib.request.Request(c.base_url + "/api/inference/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {c.token}", "X-Unsloth-Events": "1"}), timeout = 400) as s:
            for l in s:
                l = l.decode("utf-8", "replace").strip()
                if not l.startswith("data:") or "[DONE]" in l: continue
                o = json.loads(l[5:])
                if o.get("type") == "tool_start" and o.get("arguments") not in (None, {}, ""): k["calls"].append([o.get("tool_name"), o["arguments"]])
                elif o.get("type") == "tool_end": k["last_result"] = str(o.get("result"))[:160]
                elif o.get("error"): k["error"] = json.dumps(o)[:400]
                if o.get("usage") and "prompt_tokens" in o["usage"]: k["prompt_tokens"] = o["usage"]["prompt_tokens"]
                for q in o.get("choices") or []: k["text"] += (q.get("delta") or {}).get("content") or ""
    except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:400]
    k["s"] = round(time.time() - t, 1); k["text"] = k["text"][:300]; v = [x[1] for x in k["calls"] if x[0] == "generate_video"]; k["video"] = len(v); k["frame"] = any(isinstance(x, dict) and x.get("first_frame") for x in v); return k


def serve(tree, model, server, seeds):
    from studio_client import StudioClient
    x = {"tree": tree, "model": model[0], "cases": []}; r["runs"].append(x); tag = f"{tree}_{model[0].split('/')[1]}"; lp = tmp / f"server_{tag}.log"; uh = tmp / f"user_{tag}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree] / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), LLAMA_SERVER_PATH = str(server))
    srv = subprocess.Popen([sys.executable, str(H / "serve.py"), "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.post("/api/inference/load", {"model_path": model[0], "gguf_variant": model[1], "max_seq_length": 16384}); x["load_s"] = round(time.time() - t, 1); print(tree, model[0], "LOADED", x["load_s"], flush = True)
        for seed in seeds:
            for group, k, messages in asks.cases(photo):
                if k >= a.only: continue
                if (time.time() - T0) / 60 > a.lim: x["cut"] = True; continue
                q = ask(c, messages, seed, f"{tag}-{group}{k}-{seed}"); q.update(group = group, k = k, seed = seed); x["cases"].append(q); print(tree, group, k, seed, "VIDEO" if q["video"] else "-", "FRAME" if q["frame"] else "-", json.dumps(q["calls"])[:330], q.get("error", ""), "|", q["text"][:90].replace("\n", " "), f"{q['s']}s", flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(srv.pid, sig); srv.wait(60); break
            except Exception: pass
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; (O / f"server_{tag}.log").write_text("\n".join(l[:500] for l in L if "/api/health" not in l), encoding = "utf-8")
        for g in ("drawn", "other", "photo"): q = [z for z in x["cases"] if z["group"] == g]; x[g] = {"n": len(q), "video": sum(z["video"] > 0 for z in q), "frame": sum(z["frame"] for z in q), "error": sum("error" in z for z in q), "prompt_tokens": [z.get("prompt_tokens") for z in q][:3]}; print("SUM", tree, model[0], g, json.dumps(x[g]), flush = True)
        if x.get("error"): print("ERROR", tree, x["error"], *[l[:300] for l in L][-30:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    if os.environ.get("R48Y_SRV"): REAL = Path(os.environ["R48Y_SRV"])
    else: t = tmp / "llama.tar.gz"; urllib.request.urlretrieve(URL, t); d = tmp / "llama"; d.mkdir(exist_ok = True); tarfile.open(t).extractall(d); REAL = next(q for q in d.rglob("llama-server") if q.is_file())
    for m in MODELS: serve("head", m, REAL, range(1, a.seeds + 1)); a.main and serve("main", m, REAL, [1])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
