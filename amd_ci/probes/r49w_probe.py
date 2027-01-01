#!/usr/bin/env python3
"""Do a chat model and a video or picture model stay loaded together when there is room, and only then? main against the change, with the clip and the picture made while both are loaded."""
import argparse, json, os, secrets, signal, socket, subprocess, sys, tarfile, threading, time, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "r49w"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--lim", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r49w"; tmp.mkdir(parents = True, exist_ok = True); pw = "r49w-" + secrets.token_hex(8); O = out.parent / "r49w"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); TREE = {"main": head.parent / "base", "head": head}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
TAG = "b13683-mix-c46bd51"; URL = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-rocm-gfx1151.tar.gz"
VIDEO = json.loads(os.environ.get("R49W_VIDEO") or '{"model_path": "unsloth/Wan2.2-TI2V-5B-GGUF", "gguf_filename": "Wan2.2-TI2V-5B-Q4_K_M.gguf"}'); CHAT = ["unsloth/gemma-4-E4B-it-GGUF", "UD-Q4_K_XL"]; PICTURE = json.loads(os.environ.get("R49W_PICTURE") or '{"model_path": "unsloth/Z-Image-Turbo-GGUF", "gguf_filename": "z-image-turbo-Q4_K_M.gguf"}'); M = {"top": 0, "low": 1 << 40}


F = [q for n in ("mem_info_vram_used", "mem_info_gtt_used") for q in Path("/sys/class/drm").glob(f"card*/device/{n}")]


def watch():
    """Most graphics memory in use (own and borrowed from RAM) and least free RAM since the last reset."""
    while True:
        try: M["top"] = max(M["top"], sum(int(q.read_text()) for q in F)); M["low"] = min(M["low"], int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024)
        except Exception: pass
        time.sleep(0.1)


def serve(tree, server):
    from studio_client import StudioClient
    x = {"tree": tree, "cases": {}}; r["runs"].append(x); lp = tmp / f"server_{tree}.log"; uh = tmp / f"user_{tree}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree] / "studio" / "backend"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), LLAMA_SERVER_PATH = str(server)); e0 = e
    srv = subprocess.Popen([sys.executable, str(H / "serve.py"), "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        def load(what):
            t = time.time()
            try:
                if what == "chat": c.post("/api/inference/load", {"model_path": CHAT[0], "gguf_variant": CHAT[1], "max_seq_length": 16384})
                elif what == "video": c.video_load(VIDEO["model_path"], timeout = 2400, **{k: v for k, v in VIDEO.items() if k != "model_path"})
                else: c.images_load(PICTURE["model_path"], timeout = 2400, **{k: v for k, v in PICTURE.items() if k != "model_path"})
                e = None
            except Exception as ex: e = str(getattr(ex, "detail", ex))[:400]
            return [what, round(time.time() - t, 1), e]
        def loaded(): return sorted(w for w, on in (("chat", (c.get("/api/inference/status") or {}).get("active_model")), ("video", c.video_status().get("loaded")), ("picture", c.images_status().get("loaded"))) if on)
        def use(what):
            """One reply, one clip of the page's default size and length with 4 steps, or one picture."""
            t = time.time(); M.update(top = 0, low = 1 << 40)
            try:
                if what == "chat": e = ((c.post("/api/inference/chat/completions", {"model": "default", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 30, "stream": False}) or {}).get("choices") or [{}])[0].get("message", {}).get("content")
                elif what == "video": c.video_generate("a river between green hills, morning light", seed = 1, steps = 4); q = c.video_wait(timeout = 1500); e = {k: str(q.get(k))[:200] for k in ("error", "phase", "active") if q.get(k)}; v = (c.video_gallery().get("videos") or [{}])[0]; e.update({k: v.get(k) for k in ("width", "height", "num_frames", "steps")})
                else: g = c.images_generate("a red boat on a lake", seed = 1, timeout = 900); e = "pictures " + str(len(g.get("images") or g.get("ids") or []))
            except Exception as ex: e = "FAILED " + str(getattr(ex, "detail", ex))[:400]
            return [what, round(time.time() - t, 1), e, {"peak_gib": round(M["top"] / 2**30, 2), "least_ram_free_gib": round(M["low"] / 2**30, 1)}]
        def empty():
            for f in (c.video_unload, c.images_unload, lambda: c.post("/api/inference/unload", {"model_path": CHAT[0]})):
                try: f()
                except Exception: pass
            time.sleep(4)
        def free():
            q = subprocess.run([sys.executable, "-c", "import core.inference.gpu_residency as g; print('FREE', g._free_mib_by_gpu()[0][0]['free_mib'])"], cwd = be, env = e0, capture_output = True, text = True); return int([l for l in q.stdout.splitlines() if l.startswith("FREE")][-1].split()[1])
        def need(kind):
            L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if l.startswith(f"DECIDE media need {kind} {{")]; return int(L[-1].split("{0: ")[1].split("}")[0]) if L else None
        used = lambda: sum(int(q.read_text()) for q in F)
        def idle(kind):
            L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if l.startswith(f"DECIDE room {kind} ")]; return int(L[-1].split()[-1])
        def case(name, mode, order, do = (), room = None, left = None):
            """room: how much more (MiB) than the need plus the margin stays free once the first model is loaded; the rest is held by a second process. left: as another program, take all but this much (MiB) once both are loaded."""
            if (time.time() - T0) / 60 > a.lim: x["cut"] = True; return
            c.request("PUT", "/api/settings/multi-model", {"mode": mode}); time.sleep(2); k = x["cases"][f"{mode}: {name}"] = {"loads": [], "use": []}; held = None
            try:
                for n, w in enumerate(order):
                    if n and room is not None:
                        # A chat model needs what it took in the first case, beside the idle room of the loaded media model.
                        # Shared memory: Studio keeps 20 % (20747 MiB here) free of the weights plus 2048 MiB of a picture or video model.
                        if w == "chat": want = x["chat_mib"] + idle({"picture": "diffusion"}.get(order[0], order[0])) + 1024 + room
                        else: kind = {"picture": "diffusion"}.get(w, w); want = max(need(kind) + 1024, need(kind) - idle(kind) + 2048 + 20747) + room
                        f = free(); k["free_before"] = f; held = subprocess.Popen([sys.executable, str(H / "hold.py"), str(f - want)], env = e0, stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True); k["held"] = held.stdout.readline().strip(); k["free"] = free(); k["asked"] = want
                    if n == 0 and room is None: k["empty"] = free(); k["used_empty_gib"] = round(used() / 2**30, 2)
                    k["loads"].append(load(w))
                    if n == 0 and room is None: k["with_chat"] = free()
                k["stay"] = loaded(); k["used_loaded_gib"] = round(used() / 2**30, 2)
                if n and order[0] == "chat" and room is None and "chat_mib" not in x: x["chat_mib"] = k["chat_mib"] = k["empty"] - k["with_chat"]
                if left is not None and len(k["stay"]) == 2: f = free(); held = subprocess.Popen([sys.executable, str(H / "hold.py"), str(f - left)], env = e0, stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True); k["held"] = held.stdout.readline().strip(); k["free"] = free()
                for w in do:
                    if w in k["stay"]: k["use"].append(use(w))
                if do: k["stay_after"] = loaded()
            except Exception as ex: k["error"] = repr(ex)[:400]
            finally:
                if held: held.kill(); held.wait()
            print("CASE", tree, mode, name, json.dumps(k), flush = True); save(); empty()
        if tree == "head":
            case("chat, then video not on disk", "fit", ("chat", "video")); case("chat, then picture not on disk", "fit", ("chat", "picture"))
            for first in ("video", "picture"):
                case(f"chat, then {first}, just enough room", "fit", ("chat", first), (first, "chat"), room = 300)
                case(f"{first}, then chat, 12 GiB to spare", "fit", (first, "chat"), ("chat", first), room = 12288)
                case(f"chat, then {first}, 1.5 GiB short", "fit", ("chat", first), room = -1500); case(f"{first}, then chat, 1.5 GiB short", "fit", (first, "chat"), room = -1500)
                case(f"chat and {first}, then another program takes all but 0.8 GiB", "fit", ("chat", first), (first,), left = 800)
            case("chat, then video, 1.5 GiB short", "always", ("chat", "video"), room = -1500)
            case("chat and video, then another program takes all but 0.8 GiB", "always", ("chat", "video"), ("video",), left = 800)
        else:
            for mode in ("fit", "always"): case("chat, then video", mode, ("chat", "video")); case("chat, then picture", mode, ("chat", "picture"))
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(srv.pid, sig); srv.wait(100); break
            except Exception: pass
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; (O / f"server_{tree}.log").write_text("\n".join(l[:500] for l in L if "/api/health" not in l and "progress" not in l), encoding = "utf-8")
        x["decide"] = [l[:2500] for l in L if l.startswith("DECIDE")]; print(*x["decide"], sep = "\n", flush = True)
        if x.get("error"): print("ERROR", tree, x["error"], *[l[:300] for l in L][-30:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    if os.environ.get("R49W_SRV"): REAL = Path(os.environ["R49W_SRV"])
    else: t = tmp / "llama.tar.gz"; urllib.request.urlretrieve(URL, t); d = tmp / "llama"; d.mkdir(exist_ok = True); tarfile.open(t).extractall(d); REAL = next(q for q in d.rglob("llama-server") if q.is_file())
    threading.Thread(target = watch, daemon = True).start()
    for tree in ("head", "main"): serve(tree, REAL)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
