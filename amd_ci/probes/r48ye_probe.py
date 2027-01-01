#!/usr/bin/env python3
"""From the chat message to the saved clip with real models: does the clip start on the chat's picture? main against the change."""
import argparse, base64, json, os, secrets, signal, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "r48ye"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--lim", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r48ye"; tmp.mkdir(parents = True, exist_ok = True); pw = "r48ye-" + secrets.token_hex(8); O = out.parent / "r48ye"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); TREE = {"main": head.parent / "base", "head": head}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
TAG = "b13683-mix-c46bd51"; URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-rocm-gfx1151.tar.gz"
VIDEO = json.loads(os.environ.get("R48YE_VIDEO") or '{"model_path": "unsloth/Wan2.2-TI2V-5B-GGUF", "gguf_filename": "Wan2.2-TI2V-5B-Q4_K_M.gguf"}'); CHAT = ["unsloth/gemma-4-E4B-it-GGUF", "UD-Q4_K_XL"]; NAME = "generated-image-a1b2c300.png"; made = f"Generated a 1280x704 image (seed 1000) and saved it as {NAME}. Prompt used: pink flowers in a green meadow"
def url(f): return f"data:image/{'png' if f.suffix == '.png' else 'jpeg'};base64," + base64.b64encode(f.read_bytes()).decode()
CASES = {"photo": (H / "photo.jpg", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(H / "photo.jpg")}}, {"type": "text", "text": "Animate this photo. Make the clip 1 second long."}]}]),
  "drawn": (H / "drawn.png", [{"role": "user", "content": "Draw pink flowers in a meadow."}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "generate_image", "arguments": '{"prompt": "pink flowers in a green meadow"}'}}]}, {"role": "tool", "tool_call_id": "call_1", "name": "generate_image", "content": made}, {"role": "assistant", "content": "Here is your picture."}, {"role": "user", "content": "Animate it, as a clip of 1 second."}])}


def first_frame(path):
    import av
    with av.open(str(path)) as c:
        fs = [f.to_image() for f in c.decode(video = 0)]; return fs[0], fs[-1], len(fs)


def likeness(im, src):
    """Best correlation of the frame with the picture, stretched or cut to the frame's shape."""
    import numpy as np; from PIL import Image, ImageOps
    s = Image.open(src).convert("RGB"); g = lambda q: np.asarray(q.convert("L").resize((176, 176)), dtype = float).ravel(); return round(max(float(np.corrcoef(g(im), g(q))[0, 1]) for q in (s.resize(im.size), ImageOps.fit(s, im.size))), 4)


def chat(c, messages, name):
    k = {"calls": [], "results": [], "text": ""}; t = time.time(); body = {"model": "default", "messages": messages, "stream": True, "enable_tools": True, "enabled_tools": ["web_search", "python", "terminal", "edit_file", "view_image", "generate_video", "update_todos", "connect_app"], "run_tools_locally": True, "nudge_tool_calls": False, "max_tool_calls_per_message": 2, "max_tokens": 2000, "seed": 1, "session_id": name, "cancel_id": name}
    with urllib.request.urlopen(urllib.request.Request(c.base_url + "/api/inference/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {c.token}", "X-Unsloth-Events": "1"}), timeout = 1500) as s:
        for l in s:
            l = l.decode("utf-8", "replace").strip()
            if not l.startswith("data:") or "[DONE]" in l: continue
            o = json.loads(l[5:])
            if o.get("type") == "tool_start" and o.get("arguments") not in (None, {}, ""): k["calls"].append([o.get("tool_name"), o["arguments"]]); print("  call", o.get("tool_name"), json.dumps(o["arguments"])[:300], flush = True)
            elif o.get("type") == "tool_end": k["results"].append(str(o.get("result"))[:300]); print("  result", k["results"][-1], flush = True)
            elif o.get("error"): k["error"] = json.dumps(o)[:400]
            for q in o.get("choices") or []: k["text"] += (q.get("delta") or {}).get("content") or ""
    k["s"] = round(time.time() - t, 1); k["text"] = k["text"][:400]; return k


def serve(tree, server):
    from studio_client import StudioClient
    x = {"tree": tree, "cases": {}}; r["runs"].append(x); lp = tmp / f"server_{tree}.log"; uh = tmp / f"user_{tree}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree] / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), LLAMA_SERVER_PATH = str(server))
    srv = subprocess.Popen([sys.executable, str(H / "serve.py"), "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); print(tree, c.request("PUT", "/api/settings/multi-model", {"mode": "fit"}), flush = True)
        put = lambda: c.post("/api/inference/load", {"model_path": CHAT[0], "gguf_variant": CHAT[1], "max_seq_length": 16384}); show = lambda w: print(tree, w, "chat", (c.get("/api/inference/status") or {}).get("active_model"), "video", c.video_status().get("loaded"), flush = True)
        t = time.time(); c.video_load(VIDEO["model_path"], timeout = 2400, **{k: v for k, v in VIDEO.items() if k != "model_path"}); x["video_load_s"] = round(time.time() - t, 1); show("video loaded"); t = time.time(); put(); x["chat_load_s"] = round(time.time() - t, 1); show("chat loaded")
        st = c.video_status(); x["video"] = {k: st.get(k) for k in ("loaded", "family", "engine", "supports_first_frame", "transformer_quant", "text_encoder_quant", "offload_policy")}; print(tree, "LOADED", x["chat_load_s"], x["video_load_s"], json.dumps(x["video"]), flush = True); save()
        if not st.get("loaded"): raise RuntimeError("the chat model put the video model out")
        for name, (src, messages) in CASES.items():
            if (time.time() - T0) / 60 > a.lim: x["cut"] = True; break
            sid = f"r48ye-{name}"
            if name == "drawn":
                wd = subprocess.run([sys.executable, "-c", "import sys; from core.inference.tools import _get_workdir; print('WD', _get_workdir(sys.argv[1]))", sid], cwd = be, env = e, capture_output = True, text = True); wd = [l[3:] for l in wd.stdout.splitlines() if l.startswith("WD ")][-1]; (Path(wd) / NAME).write_bytes(src.read_bytes())
            before = {v["id"] for v in c.video_gallery().get("videos", [])}; k = x["cases"][name] = chat(c, messages, sid); end = time.time() + 1200; new = []
            while time.time() < end:
                new = [v for v in c.video_gallery().get("videos", []) if v["id"] not in before]
                if new or not any(q[0] == "generate_video" for q in k["calls"]): break
                time.sleep(5)
            if new:
                f = O / f"{tree}_{name}.mp4"; f.write_bytes(c.video_file(new[0]["id"])); im, last, n = first_frame(f); im.convert("RGB").save(O / f"{tree}_{name}_first.jpg", quality = 90); last.convert("RGB").save(O / f"{tree}_{name}_last.jpg", quality = 90); k.update(size = im.size, frames = n, likeness = likeness(im, src), record = {q: new[0].get(q) for q in ("mode", "width", "height", "num_frames", "seed", "conditioning", "steps")})
            print("CASE", tree, name, json.dumps({q: v for q, v in k.items() if q not in ("results",)})[:900], flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(srv.pid, sig); srv.wait(100); break
            except Exception: pass
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; (O / f"server_{tree}.log").write_text("\n".join(l[:500] for l in L if "/api/health" not in l and "progress" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", tree, x["error"], *[l[:300] for l in L][-30:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    if os.environ.get("R48YE_SRV"): REAL = Path(os.environ["R48YE_SRV"])
    else: t = tmp / "llama.tar.gz"; urllib.request.urlretrieve(URL, t); d = tmp / "llama"; d.mkdir(exist_ok = True); tarfile.open(t).extractall(d); REAL = next(q for q in d.rglob("llama-server") if q.is_file())
    for tree in ("head", "main"): serve(tree, REAL)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
