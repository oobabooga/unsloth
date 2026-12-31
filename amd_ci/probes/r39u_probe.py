#!/usr/bin/env python3
"""A tour of the models that the pages recommend on a Windows PC with 16 GB of RAM and a Radeon in the processor, Studio without PyTorch: load, new picture, second picture, edit, largest size, short clips, chat beside a picture. The RAM is really held."""
import argparse, base64, io, json, os, re, secrets, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r39u"; sys.path.insert(0, str(H)); import winmem
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--tasks", default = "zturbo"); p.add_argument("--both", action = "store_true"); p.add_argument("--floor", type = int, default = 600); p.add_argument("--debug", action = "store_true"); p.add_argument("--ram-gb", type = int, default = 16); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R39U_LIMIT_MIN", "95")); A = "/api/inference"; r = {"state": a.state, "cells": [], "servers": []}; save = lambda: out.write_text(json.dumps(r, indent = 1, default = str), encoding = "utf-8")
def find_llama():
    own = os.environ.get("UNSLOTH_STUDIO_HOME"); roots = [Path(own)] if own else []
    for root in (*roots, Path.home() / ".unsloth", Path(os.path.abspath(a.checkout)).parent):
        hit = next((q for q in sorted(root.rglob("llama.cpp")) if q.is_dir() and next(q.rglob("llama-server.exe"), None)), None) if root.exists() else None
        if hit: return str(hit)
    return ""


tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r39u"; home = tmp / ("home" if a.state == "head" else "home_base"); home.mkdir(parents = True, exist_ok = True); pw = "r39u-" + secrets.token_hex(8); fresh = [True]; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_LLAMA_CPP_PATH = find_llama(), **({"LOG_LEVEL": "DEBUG"} if a.debug else {}))
RAM = a.ram_gb * 1024 - 820; SHARED = RAM // 2; POOL = int(0.75 * SHARED) + 512 if winmem.WIN else SHARED + 512; FREE, COMMIT = RAM - 4064, RAM + 1052  # a PC sold with 16 GB: what Windows leaves of it, the shared part by Microsoft's formula, what a load can draw on
DRM = next(iter(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used")), None) if not winmem.WIN else None; chip_used = lambda: sum(int((DRM.parent / f"mem_info_{k}_used").read_text()) for k in ("gtt", "vram")) >> 20 if DRM else 0
PICKS = json.loads((H / "picks.json").read_text())
if a.ram_gb > 20: PICKS["unsloth/Qwen-Image-Edit-2511-GGUF"]["pick"].update(quant = "Q4_K_M", filename = "qwen-image-edit-2511-Q4_K_M.gguf", gib = 11.96); PICKS["unsloth/MiniMax-H3-Image-GGUF"]["pick"].update(quant = "UD-Q4_K_XL", filename = "minimax_h3_image_pruned-UD-Q4_K_XL.gguf", gib = 12.67)
CHAT = "unsloth/Qwen3-1.7B-GGUF"
NAME = {"zturbo": "unsloth/Z-Image-Turbo-GGUF", "klein2": "unsloth/FLUX.2-klein-4B-GGUF", "klein3": "unsloth/flux-3-image-klein-GGUF", "q21turbo": "unsloth/Qwen-Image-2.1-Turbo-GGUF", "h3image": "unsloth/MiniMax-H3-Image-GGUF", "qedit": "unsloth/Qwen-Image-Edit-2511-GGUF", "wan5b": "unsloth/Wan2.2-TI2V-5B-GGUF", "h3video": "unsloth/MiniMax-H3-GGUF"}; BIG = {"h3image", "qedit", "h3video"}
P1, P2 = "A lighthouse on a rocky coast at dusk, waves breaking below, a small red boat in the foreground, warm light in the windows, photograph", "A crowded night market in the rain, neon signs with the words OPEN LATE, steam rising from food stalls, a woman with a yellow umbrella, photograph"
EDIT, CLIP = "Make it winter: snow on the ground and on the roofs, keep everything else as it is", "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming, soft golden light between the trees"
KEEP = re.compile(r"prompt_upsampler|light rows|light held|light small|sd_cpp|sd-server|native|video\.|media|vae|offload|evict|swap|placement|llama_server|out of memory|OutOfMemory|failed to allocate|DeviceMemory|Traceback|Error|refus|low free", re.I); BAD = re.compile(r"out of memory|OutOfMemory|failed to allocate|ErrorOutOfDeviceMemory|bad_alloc|ErrorDeviceLost", re.I); DEBUG = re.compile(r'"level": "debug"'); SECRET = re.compile(r"assword|Bearer|token|api.key", re.I); W = winmem.Counters(tmp / "typeperf.log")
left = lambda m: LIM - (time.time() - T0) / 60 >= m


class Watch(threading.Thread):
    def __init__(s, pid): super().__init__(daemon = True); s.pid, s.on = pid, True; s.c = None; s.chip0 = chip_used(); s.kind = "images"; s.reset(); s.start()
    def reset(s): s.v = {"phases": {}}
    def run(s):
        import psutil
        q, i = psutil.Process(s.pid), 0
        while s.on:
            v = s.v; i += 1
            try:
                DRM and v.update(chip_max = max(v.get("chip_max", 0), chip_used() - s.chip0)); m = winmem.mem(); v["ram_free_min_mib"] = min(v.get("ram_free_min_mib", 1 << 30), m[0]); v["commit_max"] = max(v.get("commit_max", 0), m[2]); mine = 0
                for k in q.children(recursive = True):
                    n = k.name().lower()
                    if n.startswith(("sd-", "llama-server")): v[n[:9] + "_private"] = max(v.get(n[:9] + "_private", 0), (mine := getattr(k.memory_info(), "private", 0) >> 20)); v.setdefault("args", {})[n[:9]] = " ".join(Path(c).name if ("/" in c or "\\" in c) else c for c in k.cmdline()[1:])[:700]
                if a.debug and i % 5 == 0: v.setdefault("trace", []).append([round(time.time(), 1), m[0], m[2], mine, v.get("step", 0)])
                if i % 4 == 0 and s.c: g = s.c.get(f"{A}/{s.kind}/generate-progress", timeout = 10); g.get("active") and v["phases"].update({(k := g.get("phase") or "drawing"): v["phases"].get(k, 0) + 1}); v["step"] = max(v.get("step", 0), g.get("step") or 0)
            except Exception as e: v["watch_error"] = repr(e)[:120]
            time.sleep(0.15)
def small(b, clip):
    from PIL import Image, ImageStat
    if clip:
        import av
        with av.open(io.BytesIO(b)) as f: n = [x.to_image() for i, x in enumerate(f.decode(video = 0)) if i % 12 == 0][:4]
        i = Image.new("RGB", (sum(x.width for x in n), n[0].height)); [i.paste(x, (k * n[0].width, 0)) for k, x in enumerate(n)]
    else: i = Image.open(io.BytesIO(b)).convert("RGB")
    i.thumbnail((960, 512)); o = io.BytesIO(); i.save(o, "JPEG", quality = 80); return o.getvalue(), round(ImageStat.Stat(i.convert("L")).stddev[0], 1)


class PC:
    """One server on the small PC: the rest of the RAM is held by a second program."""
    def __init__(s, tag, more = "", pieces = "", hold = True, small = None, held = None):
        from studio_client import StudioClient
        s.tag = tag; s.x = {"tag": tag, "at_min": round((time.time() - T0) / 60, 1)}; r["servers"].append(s.x); s.state = tmp / f"ballast_{tag}.jsonl"; s.g = None
        if DRM and hold and not os.environ.get("R39U_FAKE"): s.g = subprocess.Popen([sys.executable, str(H / "gtt_hold.py"), "--leave", str(POOL)], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True); s.x["chip_hold"] = s.g.stdout.readline().strip(); print(s.x["chip_hold"], flush = True)
        if s.g and not s.x["chip_hold"].startswith("READY"): raise RuntimeError("the chip memory could not be held: " + s.x["chip_hold"] + s.g.stdout.read()[-400:])
        f = open(tmp / f"ballast_{tag}.log", "w"); s.b = subprocess.Popen([sys.executable, "-u", str(H / ("ballast.py" if winmem.WIN or os.environ.get("R39U_FAKE") else "ballast_lin.py")), "--free", str(FREE if hold else 999999), *(["--commit", str(COMMIT if hold else 999999)] if winmem.WIN or os.environ.get("R39U_FAKE") else []), "--floor", str(a.floor), "--state", str(s.state)], stdout = f, stderr = subprocess.STDOUT, cwd = H, env = env if winmem.WIN else dict(env, BALLAST_ANYWHERE = "1")); s.srv = None
        for _ in range(400):
            if "READY" in Path(f.name).read_text(errors = "replace") or s.b.poll() is not None: break
            time.sleep(1)
        if s.b.poll() is not None and not os.environ.get("BALLAST_ANYWHERE"): raise RuntimeError("the RAM could not be held: " + Path(f.name).read_text(errors = "replace")[-300:])
        with socket.socket() as q: q.bind(("127.0.0.1", 0)); port = q.getsockname()[1]
        be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; s.log = tmp / f"server_{tag}.log"; s.seen = 0
        e = dict(env, PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be), *filter(None, [os.environ.get("R39U_PYDEPS")])]), R22V_POOL = str(POOL if hold else 0), R22V_RAM = str(RAM if hold else 0), **({"R39U_MORE": more} if more else {}), **({"R39U_PIECES": pieces} if pieces else {}), **({"R22V_HELD": held} if held is not None else {}), **({"R39U_SHIM": str(SHIM), "SMALLCHIP_MIB": str(small[0]), "SMALLCHIP_OTHERS_MIB": str(small[1]), "SMALLCHIP_LOG": str(out.with_name(f"chip_{a.state}_{tag}.txt")), "R22V_ROW": f"{small[0]},{int(small[0] * 0.95)}"} if small else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        s.srv = subprocess.Popen([sys.executable, *([str(H / "stub.py")] if os.environ.get("R39U_FAKE") else [str(H / "light_server.py"), "run.py", "--api-only"]), "--host", "127.0.0.1", "--port", str(port)], cwd = H if os.environ.get("R39U_FAKE") else be, env = e, stdout = open(s.log, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); s.w = Watch(s.srv.pid); s.c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 1500)
        for _ in range(400):
            if s.srv.poll() is not None: raise RuntimeError(f"server exited {s.srv.returncode}: " + s.log.read_text(errors = "replace")[-600:])
            try: s.c.health(); break
            except Exception: time.sleep(1)
        s.c.login(); time.sleep(0 if os.environ.get("R39U_FAKE") else 10); s.w.c = s.c; q = s.c.get("/api/system", timeout = 90); s.x["system"] = {k: q.get(k) for k in ("gpu", "inference_gpu", "memory", "native_media_gpu", "image_gguf_vulkan", "torch_installed", "media_gguf_max_gb")}
    def released(s): return s.state.exists() and '"released"' in s.state.read_text()
    def lines(s):
        t = s.log.read_text(encoding = "utf-8", errors = "replace"); n, s.seen = t[s.seen:], len(t); L = [re.sub(r'^.*"event": "', "", l)[:360] for l in n.splitlines() if KEEP.search(l) and not DEBUG.search(l) and "request_completed" not in l and "assword" not in l and pw not in l]; return L[-26:], [l for l in L if BAD.search(l)][:4]
    def close(s):
        B = [json.loads(l) for l in s.state.read_text().splitlines()] if s.state.exists() else []; s.x["ballast"] = [b for b in B if b.get("event") != "touched"][-3:] + [b for b in B if b.get("event") == "touched"][-1:]; w = getattr(s, "w", None)
        if w: w.on = False
        if s.srv:
            if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(s.srv.pid)], capture_output = True)
            else: os.killpg(s.srv.pid, 9)
            s.srv.wait(60)
        for q in (s.b, s.g): q and (q.kill(), q.wait())
        save(); time.sleep(4)


def cell(s, m, name, fn, **about):
    d = {"model": m, "cell": name, "at_min": round((time.time() - T0) / 60, 1), "ram_before_mib": winmem.mem()[0], **about}; was = s.released(); s.w.reset(); t = time.time()
    try:
        q = fn(); d["http"] = 200
        if isinstance(q, tuple): d["bytes"] = len(q[0]); j, d["contrast"] = small(q[0], q[1]); out.with_name(f"{m}_{name}.jpg" if a.state == "head" else f"base_{m}_{name}.jpg").write_bytes(j); d.update(*q[2:])
        elif q: d.update(q)
    except Exception as e: d.update(http = getattr(e, "status", -1), error = str(getattr(e, "detail", None) or repr(e))[:900])
    d["s"] = round(time.time() - t, 1); d.update(s.w.v); time.sleep(1.2 if winmem.WIN else 0); d["counters"] = W.between(t, t + d["s"]); a.debug and d.update(adapter = W.series(t, t + d["s"])); d["log"], d["bad"] = s.lines(); d["ran_out_of_ram"] = not was and s.released(); d["server_alive"] = s.srv.poll() is None; r["cells"].append(d); save(); print("CELL", m, name, json.dumps({k: d.get(k) for k in ("http", "s", "error", "enhanced", "ram_free_min_mib", "ran_out_of_ram", "contrast", "bad", "plan_gib", "memory_notice", "kept")}, default = str)[:900], flush = True); return d
def fields(m):
    k = PICKS[NAME[m]]; return {"model_kind": "gguf", "gguf_filename": k["pick"]["filename"], "int8_attention": "auto", **({"cpu_offload": False} if k["kind"] == "image" else {})}
def load(s, m, tag = ""):
    k = PICKS[NAME[m]]; kind = s.w.kind = "video" if k["kind"] == "video" else "images"; body = fields(m); st = {}
    def ask():
        for i in range(4):
            q = s.c.post(f"{A}/{kind}/download-plan", {"model_path": NAME[m], **body}, timeout = 180)
            if not q.get("plan_failed"): break
            time.sleep(75)
        ram = s.x["system"]["memory"]["available_gb"]; offered = any(x["id"] == NAME[m] for x in s.c.get(f"{A}/media/catalog", timeout = 90)["models"]); return {"file": k["pick"], "offered": offered, "page_would_say_it_fits": k["pick"]["gib"] <= 0.7 * ram, "plan_gib": round((q.get("total_bytes") or 0) / 2**30, 1), **{x: q.get(x) for x in ("plan_failed", "incompatible_reason", "memory_notice")}}
    if not tag: cell(s, m, "plan", ask)
    if m in ("klein3", "h3image"):
        q = lambda: s.c.get(f"{A}/images/prompt-upsampler/status", params = {"family": k["family"]}, timeout = 60)
        if not q().get("downloaded"): s.c.post(f"{A}/images/prompt-upsampler/download?family={k['family']}", {}, timeout = 60)
        t = time.time()
        while not q().get("downloaded") and time.time() - t < 420: time.sleep(3)
    def go(): nonlocal st; st = (s.c.images_load if kind == "images" else s.c.video_load)(NAME[m], timeout = 1500, poll = 1, **body); return {"status": {x: st.get(x) for x in ("engine", "device", "offload_policy", "text_encoder_quant", "workflows", "defaults", "supports_prompt_upsampler", "conditioning")}}
    d = {}
    for i in range(4):  # GitHub limits the runner's address: the engine's download fails
        d = cell(s, m, tag + ("load" if not i else f"load_try{i + 1}"), go)
        if d["http"] == 200 or not re.search(r"rate limit|429|403|github", str(d.get("error")), re.I): break
        time.sleep(90)
    return st if d["http"] == 200 else None
def picture(s, m, st, name, prompt, seed, steps = None, size = None, edit = None):
    rc = PICKS[NAME[m]]["recipe"]; w, h = size or (rc.get("width") or 1024, rc.get("height") or 1024); con = st.get("conditioning") or {}; body = {"width": w, "height": h, "steps": steps or rc["steps"], "guidance": rc["guidance"], "seed": seed, "seed_is_random": True, "batch_size": 1, "live_preview": True, "loras": [], **({"enhance_prompt": True} if st.get("supports_prompt_upsampler") else {})}; got = {}
    if edit: res = con.get("reference_resolutions") or []; body.update(workflow = "edit" if "edit" in (st.get("workflows") or []) else "reference", init_image = edit, **({"reference_resolution": 1024 if 1024 in res else res[0]} if res else {}))
    def go():
        done = threading.Event()
        def late():
            if done.wait(900): return
            got["late"] = True
            try: s.c.images_cancel()
            except Exception: pass
        threading.Thread(target = late, daemon = True).start()
        try: j = s.c.images_generate(prompt, timeout = 1200, **body)
        finally: done.set()
        i = j["images"][0]; got["raw"] = s.c.images_file(i["id"]); return got["raw"], False, {"enhanced": i.get("prompt_enhancement"), "size": [i.get("width"), i.get("height")]}
    d = cell(s, m, name, go, asked = {k: v for k, v in body.items() if k != "init_image"}); d["cancelled_by_the_probe"] = bool(got.get("late")); return got.get("raw")


def images(s, m):
    st = load(s, m)
    if not st: return
    if st.get("supports_prompt_upsampler"): cell(s, m, "warm", lambda: {"warm": s.c.post(f"{A}/images/prompt-upsampler/warm", timeout = 60)}); time.sleep(0 if os.environ.get("R39U_FAKE") else 12)
    big = m in BIG; n = 2 if big else None; flows = st.get("workflows") or []; raw = None
    if m != "qedit": raw = picture(s, m, st, "new", P1, 11, n)
    if not big: picture(s, m, st, "second", P2, 12, n)
    if {"edit", "reference"} & set(flows): picture(s, m, st, "edit", EDIT, 13, n, edit = "data:image/png;base64," + base64.b64encode(raw or (H / "start.jpg").read_bytes()).decode())
    con = st.get("conditioning") or {}; mult = con.get("dimension_multiple") or 16; e = min(con.get("max_output_side") or 2048, int((con.get("max_output_pixels") or 2048 * 2048) ** 0.5)) // mult * mult
    if not big and 1024 < e <= 2048 and left(12): picture(s, m, st, "largest", P1, 14, 4, (e, e))
def video(s, m, name = "short", tag = "", st = None, size = None, frames = 49, steps = 3):
    raw = []; st = st or load(s, m, tag)
    if not st: return
    d = st.get("defaults") or {}; w, h = d.get("default_resolution") or (d.get("resolution_presets") or [[1280, 704]])[0]; step, off = d.get("frame_step") or 4, d.get("frame_offset", 1); lo = d.get("min_num_frames") or 0; n = max(1, round((frames - off) / step)) * step + off; w, h = size or (w, h)
    if n < lo: n = -(-(lo - off) // step) * step + off
    body = {"width": w, "height": h, "num_frames": n, "fps": d.get("fps") or 24, "steps": steps, "guidance": PICKS[NAME[m]]["recipe"]["guidance"], "seed": 21, "live_preview": True}
    def go():
        s.c.video_generate(CLIP, request_id = secrets.token_hex(8), **body); t = time.time()
        while True:
            q = s.c.video_generate_progress(timeout = 180)
            if not q.get("active") and q.get("phase") == "completed" and q.get("video"): raw.append(s.c.video_file(q["video"]["id"])); return raw[0], True
            if not q.get("active") and (q.get("phase") in ("failed", "cancelled") or q.get("error")): raise RuntimeError(f"{q.get('phase')}: {q.get('error')}")
            if time.time() - t > 2400: s.c.video_cancel(); raise RuntimeError(f"cancelled by the probe after 40 min, phase {q.get('phase')}, step {q.get('step')}/{q.get('total_steps')}")
            time.sleep(1)
    cell(s, m, name, go, asked = body, page_default_frames = d.get("num_frames") or d.get("default_num_frames")); return (st, raw[0] if raw else None)
def chat(s, _):
    v = s.c.get("/api/hub/gguf-variants", params = {"repo_id": CHAT}, timeout = 90)["default_variant"]; ask = lambda: {"answer": str(s.c.post("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 48}, timeout = 240)["choices"][0]["message"])[:200]}
    for mode in ("fit", "off"):
        s.w.kind = "images"; s.c.images_unload(); s.c.request("PUT", "/api/settings/multi-model", {"mode": mode}); cell(s, "chat", f"{mode}_load", lambda: {"load": str(s.c.post(f"{A}/load", {"model_path": CHAT, "gguf_variant": v, "max_seq_length": 0}, timeout = 600))[:200]}); cell(s, "chat", f"{mode}_ask1", ask); st = load(s, "zturbo", f"chat_{mode}_"); kept = lambda: {"kept": s.c.get(f"{A}/status", timeout = 60).get("active_model")}
        if st: cell(s, "chat", f"{mode}_still", kept); picture(s, "zturbo", st, f"chat_{mode}", P1, 31, 4); cell(s, "chat", f"{mode}_ask2", ask, may_be_gone = mode == "off"); cell(s, "chat", f"{mode}_end", kept)


def fetch(tasks):
    """The large files first, on the whole machine, from the runner's mirror. What they are comes from the server's own plan."""
    F = {"zturbo": [("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")], "klein2": [("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")], "klein3": [("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-pup-GGUF", "flux-3-image-klein-pup-UD-Q4_K_XL.gguf"), ("unsloth/flux-3-image-klein-pup-GGUF", "mmproj-F16.gguf")], "q21turbo": [("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"), ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "mmproj-F16.gguf")],
         "h3image": [("unsloth/MiniMax-H3-GGUF", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"), ("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors"), ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-UD-Q4_K_XL.gguf"), ("unsloth/Qwen3.5-9B-GGUF", "mmproj-F16.gguf")], "qedit": [("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"), ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf")], "wan5b": [("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q8_0.gguf"), ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors")], "h3video": [("unsloth/MiniMax-H3-GGUF", f) for f in ("qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "vae/official/minimax_h3_video_vae_fp16.safetensors", "vae/official/minimax_h3_audio_vae_fp32.safetensors")]}
    for m in tasks:
        for repo, f in ([(NAME[m], PICKS[NAME[m]]["pick"]["filename"])] if m in NAME else [(NAME["zturbo"], PICKS[NAME["zturbo"]]["pick"]["filename"])]) + F.get(m, F["zturbo"]):
            if any(x[:2] == [repo, f] for x in r.setdefault("fetch", [])): continue
            t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r["fetch"].append([repo, f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()


def r40r():
    """Wan 2.2 5B decoded in one piece and in pieces, first on the whole PC, then at the page's own length on the small one."""
    import av, numpy as np
    def frames(b):
        with av.open(io.BytesIO(b)) as f: return [x.to_ndarray(format = "gray").astype(float) for x in f.decode(video = 0)]
    sharp = lambda v: float(np.mean([np.abs(4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]).mean() for x in v])); first = {}; sizes = {"short": (None, 49), "steps12": (None, 49)}
    for arm, how, hold, cells in (("free_rule", "", False, ("full", "steps12")), ("free_pieces", "pieces", False, ("full", "steps12")), ("small_rule", "", True, ("full",))):
        if not left(18 if hold else 10): r["not_run"].append(arm); continue
        s = None
        try:
            s = PC(arm, pieces = how, hold = hold); st = None
            for c in cells:
                size, n = sizes.get(c, (None, 121)); st, raw = video(s, "wan5b", f"{arm}_{c}", f"{arm}_", st, size, n, 12 if c == "steps12" else 3) or (st, None)
                if raw is None: continue
                x = frames(raw); y = first.setdefault(c, x); k = min(len(x), len(y)); e = np.mean([((p - q) ** 2).mean() for p, q in zip(x, y)]); r["pixels"].append({"arm": f"wan5b {arm}", "cell": c, "mean_of_255": round(float(np.mean([np.abs(p - q).mean() for p, q in zip(x, y)])), 3), "over_8": round(float(np.mean([(np.abs(p - q) > 8).mean() for p, q in zip(x, y)])), 4), "psnr": round(float(10 * np.log10(65025 / max(e, 1e-9))), 1), "frames": len(x), "sharpness": round(sharp(x), 3)}); print("PIXELS", r["pixels"][-1], flush = True)
        except Exception as e: r["servers"][-1]["error"] = repr(e)[:800]; print("ARM FAILED", arm, repr(e)[:800], flush = True)
        finally:
            if s: s.close(); s.log.exists() and out.with_name(f"server_wan5b_{arm}.txt").write_text("\n".join(l[:700] for l in s.log.read_text(encoding = "utf-8", errors = "replace").splitlines() if KEEP.search(l) and "request_completed" not in l and not SECRET.search(l) and pw not in l)[-200000:], encoding = "utf-8")


SHIM = tmp / "vulkan-1.dll"; CHIP = SHARED + 512
def build():
    """The test library, compiled here; then the same program must see the real chip without it and the small one with it."""
    if os.environ.get("R39U_FAKE"): return
    q = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(tmp / "zig"), "ziglang==0.13.0"], capture_output = True, text = True); e = dict(env, ZIG_GLOBAL_CACHE_DIR = str(tmp / "zc"), ZIG_LOCAL_CACHE_DIR = str(tmp / "zc"))
    c = subprocess.run([str(tmp / "zig/ziglang/zig.exe"), "cc", "-target", "x86_64-windows-gnu", "-shared", "-O2", "-o", str(SHIM), str(H / "smallchip.c")], capture_output = True, text = True, env = e); r["build"] = [q.returncode, q.stderr[-300:], c.returncode, c.stderr[-600:]]; t = {}
    for name, extra in (("real", {}), ("small", {"CHIPMEM_DLL": str(SHIM), "SMALLCHIP_MIB": str(CHIP), "SMALLCHIP_LOG": str(out.with_name("chip_check.txt"))})):
        k = subprocess.run([sys.executable, str(H / "chipmem.py"), "take", "20"], env = dict(env, **extra), capture_output = True, text = True); t[name] = [json.loads(l) for l in k.stdout.splitlines() if l.startswith("{")] or k.stderr[-600:]
    r["chip_check"] = t; print("CHIP CHECK", json.dumps(t)[:1500], flush = True); got = t["small"][-1].get("mib") if isinstance(t["small"], list) else None
    if not SHIM.exists() or got is None or got > CHIP: raise RuntimeError("VOID: the test library does not hold the chip down: " + json.dumps(r["build"]))


REF = tmp / "ref"
def compare():
    """Every kept picture against the one of an unlimited engine, same seed."""
    import numpy as np
    from PIL import Image
    px = lambda f: np.asarray(Image.open(f).convert("RGB")).astype(float); r["pixels"] = []
    for f in sorted(REF.glob("*.png")) if REF.exists() else []:
        state, m, others, cell_ = f.stem.split("~"); g = REF / f"head~{m}~free~{cell_}.png"
        if others == "free" or not g.exists(): continue
        x, y = px(f), px(g); d = np.abs(x - y); r["pixels"].append({"arm": f"{state} {m} held {others}", "cell": cell_, "mean_of_255": round(float(d.mean()), 3), "over_8": round(float((d.max(2) > 8).mean()), 4), "psnr": round(float(10 * np.log10(65025 / max(((x - y) ** 2).mean(), 1e-9))), 1)}); print("PIXELS", r["pixels"][-1], flush = True)


def keep_log(s, tag): s.log.exists() and out.with_name(f"server_{a.state}_{tag}.txt").write_text("\n".join(l[:700] for l in s.log.read_text(encoding = "utf-8", errors = "replace").splitlines() if KEEP.search(l) and "request_completed" not in l and not SECRET.search(l) and pw not in l)[-200000:], encoding = "utf-8")
def held_check():
    """The real reading at an engine start: with nothing before it, after an engine that held weights, and beside a chat model that stays."""
    s = None
    try:
        s = PC("held"); st = load(s, "q21turbo", "held_"); st and picture(s, "q21turbo", st, "held_new", P1, 11, 2); load(s, "zturbo", "held_after_engine_")
        v = s.c.get("/api/hub/gguf-variants", params = {"repo_id": CHAT}, timeout = 90)["default_variant"]; s.c.images_unload(); s.c.request("PUT", "/api/settings/multi-model", {"mode": "fit"}); cell(s, "chat", "held_chat_load", lambda: {"load": str(s.c.post(f"{A}/load", {"model_path": CHAT, "gguf_variant": v, "max_seq_length": 0}, timeout = 600))[:200]}); load(s, "zturbo", "held_beside_chat_"); cell(s, "chat", "held_chat_after", lambda: {"kept": s.c.get(f"{A}/status", timeout = 60).get("active_model")})
        r["held_lines"] = [re.sub(r'^.*"event": "', "", l)[:260] for l in s.log.read_text(encoding = "utf-8", errors = "replace").splitlines() if "light held real" in l or "vram_budget" in l or "starting sd-server" in l]; [print("HELD", l, flush = True) for l in r["held_lines"]]
    except Exception as e: r["servers"][-1]["error"] = repr(e)[:800]; print("HELD FAILED", repr(e)[:800], flush = True)
    finally:
        if s: s.close(); keep_log(s, "held")


def shim(others, m, cells, side = "both"):
    """others: MiB held by other programs on the small chip, which only Studio's reading shows; "free" = the whole chip, no limit."""
    tag = f"{m}_held{others}"; free = others == "free"
    if side == "head" and a.state != "head": return
    if not left(14): r["not_run"].append(tag); return
    s = None
    try:
        s = PC(tag, small = None if free else (CHIP, others), held = "0" if free else str(others)); st = None
        for c in cells:
            if m == "wan5b": st, raw = video(s, m, f"held{others}_{c}", f"held{others}_", st, None, int(c)) or (st, None); continue
            st = st or load(s, m, f"held{others}_")
            if not st: break
            two = 2 if m in BIG else None; b = picture(s, m, st, f"held{others}_{c}", *{"new": (P1, 11, two), "edit": (EDIT, 13, two), "largest": (P1, 14, 4, (2048, 2048))}[c], edit = "data:image/png;base64," + base64.b64encode((H / "start.jpg").read_bytes()).decode() if c == "edit" else None)
            if b: REF.mkdir(exist_ok = True); (REF / f"{a.state}~{m}~{others}~{c}.png").write_bytes(b)
        if not free and not os.environ.get("R39U_FAKE") and "peak" not in (out.with_name(f"chip_{a.state}_{tag}.txt").read_text() if out.with_name(f"chip_{a.state}_{tag}.txt").exists() else ""): r["servers"][-1]["error"] = "VOID: the engine did not use the test library"
    except Exception as e: r["servers"][-1]["error"] = repr(e)[:800]; print("ARM FAILED", tag, repr(e)[:800], flush = True)
    finally:
        if s: s.close(); keep_log(s, tag)
SHIMS = {"shimt": [(1024, "q21turbo", ("largest", "edit")), (512, "q21turbo", ("largest", "edit")), (0, "q21turbo", ("largest", "edit")), (512, "klein3", ("new",), "head"), (1024, "klein3", ("new",), "head"), ("free", "q21turbo", ("largest", "edit"), "head"), (1024, "qedit", ("edit",))]}


ARMS = {"today": "", "q8": "--model-args qwen_image_2_1_prefix_cache_type=q8_0", "off": "--model-args qwen_image_2_1_prefix_cache=false", "budget6": "--max-vram 6.0", "budget5": "--max-vram 5.0", "budget6q8": "--max-vram 6.0 --model-args qwen_image_2_1_prefix_cache_type=q8_0", "today2": "", "disk6": "--params-backend te=cpu,diffusion=cpu --max-vram 6.0"}
R40L = {"r47h": [("h3image", ["today", "budget6"], ("new",))], "r40l": [("q21turbo", [k for k in ARMS if k != "disk6"], ("new", "edit"))], "r40lin": [("q21turbo", ["today", "budget6", "disk6", "today2"], ("new", "edit"))], "r40l2": [("qedit", ["today", "budget6"], ("edit",)), ("h3image", ["today", "budget6"], ("new", "edit")), ("q21turbo", ["today", "budget6"], ("largest",))]}
def r40l(m, arms, cells):
    """One new picture and one edit of the same photo, same seeds, per engine setting: seconds, memory, pixels against today."""
    import numpy as np
    from PIL import Image
    first, src = {}, None; two = 2 if m in BIG else None; px = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).astype(float)
    for arm in arms:
        more = ARMS.get(arm, "")
        if not left(12): r["not_run"].append(f"{m} {arm}"); continue
        s = None
        try:
            s = PC(arm, more); st = load(s, m, f"{arm}_")
            if not st: continue
            if more and not os.environ.get("R39U_FAKE") and f"light engine starts with {more}" not in s.log.read_text(encoding = "utf-8", errors = "replace"): raise RuntimeError("VOID: the engine did not get " + more)
            for name in cells:
                if name == "edit": src = src or "data:image/png;base64," + base64.b64encode((H / "start.jpg").read_bytes()).decode()
                raw = picture(s, m, st, f"{arm}_{name}", *{"new": (P1, 11, two), "edit": (EDIT, 13, two), "largest": (P1, 14, 4, (2048, 2048))}[name], edit = src if name == "edit" else None)
                if raw is None: continue
                if name == "new" and src is None: src = "data:image/png;base64," + base64.b64encode(raw).decode()
                x = px(raw); y = first.setdefault(name, x); d = np.abs(x - y); r["pixels"].append({"arm": f"{m} {arm}", "cell": name, "mean_of_255": round(float(d.mean()), 3), "over_8": round(float((d.max(2) > 8).mean()), 4), "psnr": round(float(10 * np.log10(65025 / max(((x - y) ** 2).mean(), 1e-9))), 1)}); print("PIXELS", r["pixels"][-1], flush = True)
        except Exception as e: r["servers"][-1]["error"] = repr(e)[:800]; print("ARM FAILED", arm, repr(e)[:800], flush = True)
        finally:
            if s: s.close(); s.log.exists() and out.with_name(f"server_{m}_{arm}.txt").write_text("\n".join(l[:700] for l in s.log.read_text(encoding = "utf-8", errors = "replace").splitlines() if KEEP.search(l) and "request_completed" not in l and not SECRET.search(l) and pw not in l)[-200000:], encoding = "utf-8")


def heap():
    """Can a second program make the chip's memory small for the engine, as on a PC with 16 GB? Readings and a real allocation test, without and with it."""
    f = [sys.executable, "-u", str(H / "chipmem.py")]; o = r["heap"] = {}; run = lambda *x: (lambda q: [json.loads(l) for l in q.stdout.splitlines() if l.startswith("{")] or q.stderr[-600:])(subprocess.run([*f, *x], capture_output = True, text = True, timeout = 400, env = env))
    o["read"] = run("read"); o["take_alone"] = run("take", "20"); q = subprocess.Popen([*f, "hold", str(POOL)], stdout = open(tmp / "hold.txt", "w"), stderr = subprocess.STDOUT, env = env); t = time.time()
    while time.time() - t < 240 and '"holding"' not in (tmp / "hold.txt").read_text() and q.poll() is None: time.sleep(1)
    o["ram_free_mib"] = winmem.mem()[0]; o["read_beside_holder"] = run("read"); o["take_beside_holder"] = run("take", "20"); o["read_after"] = run("read"); q.kill(); o["holder"] = (tmp / "hold.txt").read_text().splitlines()[-3:]; print("HEAP", json.dumps(o)[:6000], flush = True)


try:
    if a.tasks == "heap":
        if a.state == "head": heap()
    elif a.tasks == "r40r":
        if a.state == "head": r.update(tasks = ["r40r"], not_run = [], pixels = []); os.environ.get("R39U_FAKE") or fetch(["wan5b"]); r40r()
    elif a.tasks in SHIMS:
        P = SHIMS[a.tasks]; r.update(tasks = [a.tasks], not_run = []); os.environ.get("R39U_FAKE") or fetch(list(dict.fromkeys([p[1] for p in P if len(p) < 4 or a.state == "head"] + ["zturbo"]))); build()
        if a.state == "head": held_check()
        for p in P: shim(*p); compare(); save()
    elif a.tasks in R40L:
        if a.state == "head":
            P = R40L[a.tasks]; r.update(tasks = [a.tasks], not_run = [], pixels = []); os.environ.get("R39U_FAKE") or fetch([p[0] for p in P])
            for p in P: r40l(*p)
    elif a.state == "head" or a.both:
        T = a.tasks.split(","); r.update(tasks = T, pc = {"RAM": RAM, "FREE": FREE, "POOL": POOL, "SHARED": SHARED}, not_run = [])
        if not os.environ.get("R39U_FAKE"): fetch(T)
        s = None
        for m in T:
            if not left(8 if m not in BIG else 15): r["not_run"].append(m); print("NOT RUN", m, "no time left", flush = True); continue
            try:
                s = PC(m); (chat if m == "chat" else video if m in ("wan5b", "h3video") else images)(s, m)
            except Exception as e: r["servers"][-1]["error"] = repr(e)[:800]; print("SERVER FAILED", m, repr(e)[:800], flush = True)
            finally:
                if s:
                    try: s.close()
                    except Exception as e: print("close", repr(e)[:200], flush = True)
                    if s.log.exists() if hasattr(s, "log") else False: out.with_name(f"server_{m}.txt" if a.state == "head" else f"base_server_{m}.txt").write_text("\n".join(l[:700] for l in s.log.read_text(encoding = "utf-8", errors = "replace").splitlines() if KEEP.search(l) and "request_completed" not in l and not SECRET.search(l) and pw not in l)[-400000:], encoding = "utf-8")
                s = None
except Exception as e: r["error"] = repr(e)[:800]
W.stop(); r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
