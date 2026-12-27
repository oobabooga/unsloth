#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: chat replies that ask for one or four pictures. main, 01 (the image model stays loaded for the reply's pictures) and 02 (a single picture is shown at once too), twice in turns, same seeds. Then a real model and Stop."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, stat, subprocess, sys, tarfile, threading, time, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "r33t"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--lim", type = float, default = 45)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r33t"; tmp.mkdir(parents = True, exist_ok = True); pw = "r33t-" + secrets.token_hex(8); O = out.parent / "r33t"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)); TREE = {"main": head.parent / "base", "01": head, "02": tmp / "tree02"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
TAG = "b13683-mix-c46bd51"; URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-rocm-gfx1151.tar.gz"
IMAGE = json.loads(os.environ.get("R33T_IMAGE") or '{"model_path": "black-forest-labs/flux-3-image-klein", "engine": "diffusers"}'); CHAT = json.loads(os.environ.get("R33T_CHAT") or '["unsloth/gemma-4-E4B-it-GGUF", "Q4_K_M"]'); REALCHAT = json.loads(os.environ.get("R33T_REALCHAT") or '["unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_M"]')

NAMES = [IMAGE["model_path"], "unsloth/" + IMAGE["model_path"].split("/")[-1] + "-FP8"]


def used():
    """Memory of all graphics cards (own + shared) and of the PC, MiB."""
    g = 0
    for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try: g = max(g, (int(f.read_text()) + int((f.parent / "mem_info_vram_used").read_text())) >> 20)
        except Exception: pass
    m = dict(re.findall(r"^(\w+):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)); return g, (int(m["MemTotal"]) - int(m["MemAvailable"])) >> 10


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def message(c, x, name, text, home, cut_after = None):
    """One chat message as a page sends it: when each picture is shown, when the reply ends."""
    from PIL import Image
    k = {"name": name, "events": [], "text": ""}; x["messages"].append(k); peak = [0, 0]; on = [True]; before = set(home.rglob("*.png"))
    def watch():
        while on[0]: peak[:] = [max(*q) for q in zip(peak, used())]; time.sleep(0.1)
    w = threading.Thread(target = watch, daemon = True); w.start(); t = time.time()
    body = {"model": "default", "messages": [{"role": "user", "content": text}], "stream": True, "enable_tools": True, "enabled_tools": ["generate_image"], "image_generator": IMAGE["name"], "max_tokens": 1200, "temperature": 0.7, "seed": 7, "session_id": name, "cancel_id": name}
    try:
        with urllib.request.urlopen(urllib.request.Request(c.base_url + "/api/inference/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {c.token}", "X-Unsloth-Events": "1"}), timeout = 1500) as s:
            for l in s:
                l = l.decode("utf-8", "replace").strip()
                if not l.startswith("data:") or "[DONE]" in l: continue
                o = json.loads(l[5:]); now = round(time.time() - t, 2)
                if o.get("type") in ("tool_start", "tool_end"):
                    k["events"].append([now, o["type"], str(o.get("result") or o.get("arguments"))[:200]])
                    if o["type"] == "tool_end" and cut_after and sum(e[1] == "tool_end" for e in k["events"]) == cut_after: k["stop"] = c.post("/api/inference/cancel", {"cancel_id": name}); k["stopped_at"] = now
                elif o.get("error"): k["events"].append([now, "error", json.dumps(o)[:400]])
                for q in o.get("choices") or []:
                    d = (q.get("delta") or {}).get("content")
                    if d:
                        if not k["text"].strip() and d.strip(): k["first_text_after"] = now
                        k["text"] += d
    except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:600]
    k["s"] = round(time.time() - t, 2); on[0] = False; w.join(3); k["peak_gpu_mib"], k["peak_ram_mib"] = peak; k["text"] = k["text"][:500]
    new = sorted(set(home.rglob("*.png")) - before, key = lambda f: f.stat().st_mtime); px = []
    for f in new:
        try: h = hashlib.sha256(Image.open(f).convert("RGB").tobytes()).hexdigest()[:12]
        except Exception: continue
        if h not in px: px.append(h); x["tree"] == "01" and shutil.copy(f, O / f"{name}_{len(px)}_{h}.png")
    k["pixels"] = px; k["shown"] = [e[0] for e in k["events"] if e[1] == "tool_end"]
    print(x["tree"], json.dumps({q: v for q, v in k.items() if q != "events"}), flush = True)
    for e in k["events"]:
        if e[1] == "error" or (e[1] == "tool_end" and "Generated" not in e[2]): print("   ", e, flush = True)
    save()


def serve(tree, n, chat, server, todo):
    from studio_client import StudioClient
    if (time.time() - T0) / 60 > a.lim: r["runs"].append({"tree": tree, "round": n, "cut": True}); print("CUT", tree, n, flush = True); save(); return
    x = {"tree": tree, "round": n, "chat": chat, "messages": []}; r["runs"].append(x); lp = tmp / f"server_{tree}_{n}.log"; uh = tmp / f"user_{tree}_{n}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree] / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R33T_PYDEPS")])]), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), LLAMA_SERVER_PATH = str(server), R33T_REAL = str(REAL))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.images_load(timeout = 3000, poll = 0.5, **{k: v for k, v in IMAGE.items() if k != "name"}); q = c.images_status(); x["image_load_s"] = round(time.time() - t, 1); x["image"] = {k: q.get(k) for k in ("engine", "family", "repo_id", "transformer_quant", "text_encoder_quant", "offload_policy")}; c.images_unload()
        t = time.time(); c.post("/api/inference/load", {"model_path": chat[0], "gguf_variant": chat[1], "max_seq_length": 16384}); x["chat_load_s"] = round(time.time() - t, 1); print(tree, n, "LOADED", x["image_load_s"], x["chat_load_s"], json.dumps(x["image"]), flush = True); save()
        for IMAGE["name"] in (NAMES if chat is not REALCHAT else [IMAGE["name"]]):
            if chat is REALCHAT: break
            message(c, x, "name", "Draw a forest [pics=1 seed=70]", uh)
            if not any("no downloaded image model" in e[2] for e in x["messages"][-1]["events"]): break
            x["messages"].pop()
        x["name"] = IMAGE["name"]
        for name, text, cut in todo: message(c, x, f"{name}", text, uh, cut)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; x["swap"] = [l.split("chat image swap:")[1].strip()[:200] for l in L if "chat image swap:" in l]; x["image_loads"] = sum(l.startswith("image_loaded") for l in x["swap"]); x["chat_loads"] = sum(l.startswith("chat_reloaded") for l in x["swap"])
        (O / f"server_{tree}_{n}.log").write_text("\n".join(l[:500] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8"); print(tree, n, "image loads", x["image_loads"], "chat loads", x["chat_loads"], flush = True)
        if x.get("error"): print("ERROR", tree, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    shutil.copytree(head / "studio", TREE["02"] / "studio", symlinks = True, ignore = shutil.ignore_patterns("node_modules", ".git")); [shutil.copytree(head / d, TREE["02"] / d, symlinks = True) for d in ("unsloth", "tests/_shared") if (head / d).exists() and not (TREE["02"] / d).exists()]
    f = TREE["02"] / "studio/backend/core/inference/tool_loop_controller.py"; s = f.read_text(encoding = "utf-8"); assert s.count("if pictures > 1:") == 1; f.write_text(s.replace("if pictures > 1:", "if pictures:"), encoding = "utf-8")
    if os.environ.get("R33T_SRV"): srvdir = Path(os.environ["R33T_SRV"])
    else: t = tmp / "llama.tar.gz"; urllib.request.urlretrieve(URL, t); srvdir = tmp / "llama"; srvdir.mkdir(exist_ok = True); tarfile.open(t).extractall(srvdir)
    REAL = next(q for q in srvdir.rglob("llama-server") if q.is_file()); FAKE = REAL.parent / "standin" / "llama-server"; FAKE.parent.mkdir(exist_ok = True); FAKE.write_text(f'#!/bin/sh\nexport LD_LIBRARY_PATH="{REAL.parent}:$LD_LIBRARY_PATH"\nexec "{sys.executable}" -I "{H / "standin.py"}" "$@"\n'); FAKE.chmod(0o755)
    one, four = ("one", "Draw a forest [pics=1 seed=50]", None), ("four", "Draw me the four seasons [pics=4 seed=1]", None); todo = [one, four, ("one_again", *one[1:]), ("four_again", *four[1:])]
    for n in (1, 2):
        for tree in ("main", "01", "02"): serve(tree, n, CHAT, FAKE, todo)
    ask = "Draw me the four seasons, one picture each."
    for tree in ("01", "main"): serve(tree, 3, REALCHAT, REAL, [("real", ask, None)] + ([("real_stop", ask, 2), ("after_stop", "Say hello in one word.", None)] if tree == "01" else []))
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
