#!/usr/bin/env python3
"""Full-size GGUF files on this chip: Studio fetches what its own plan names, loads each file and draws with it. Head state only."""
import argparse, base64, contextlib, hashlib, io, json, os, re, secrets, shutil, signal, socket, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r45h"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "a"); p.add_argument("--budget", type = float, default = 90)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "plan": a.plan, "cells": {}}; T0 = time.time()
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r45h"; HUB = tmp / "hf/hub"; HUB.mkdir(parents = True, exist_ok = True); home = tmp / "home"; pw = "r45h-" + secrets.token_hex(8)
if os.environ.get("HF_ENDPOINT"): os.environ["HUBPIN_MIRROR"] = os.environ["HF_ENDPOINT"]
import hubpin
from studio_client import StudioClient
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_ENDPOINT = hubpin.start(), HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(HUB), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw, NO_PROXY = "127.0.0.1,localhost")
def left(): return a.budget - (time.time() - T0) / 60
def disk(): return round(shutil.disk_usage(tmp).free / 1e9)
def ram(): return round(int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 1e6, 1)
def cached(): return {str(f.relative_to(HUB)).split("/snapshots/")[0][8:].replace("--", "/", 1) + "/" + str(f).split("/snapshots/")[1].split("/", 1)[1]: f.stat().st_size for f in HUB.glob("models--*/snapshots/*/**/*") if f.is_file()}
def argv():
    o = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit(): continue
        with contextlib.suppress(Exception):
            c = [x.decode() for x in (d / "cmdline").read_bytes().split(b"\0")]
            if Path(c[0]).name.startswith("sd-"): o.append(re.sub(r"[^\s\"]*/([^/\s\"]+)", r"\1", " ".join(c))[:1500])
    return o
lp = tmp / "server.log"; srv = None
def log_from(n): return [l[:500] for l in lp.read_text(errors = "replace")[n:].splitlines() if pw not in l and "assword" not in l]
class Steps:
    """When each denoising step ended, as the page's own progress says"""
    def __init__(self, get): self.get, self.at, self.stop, self.argv = get, {}, False, []; self.t = threading.Thread(target = self.go, daemon = True); self.t.start()
    def go(self):
        while not self.stop:
            with contextlib.suppress(Exception):
                q = self.get(); s = q.get("step") or 0
                if q.get("active") and s and s not in self.at: self.at[s] = time.time()
                if len(self.at) == 2 and not self.argv: self.argv = argv()
            time.sleep(0.25)
    def end(self):
        self.stop = True; self.t.join(5); k = sorted(self.at); d = [(self.at[y] - self.at[x]) / (y - x) for x, y in zip(k, k[1:])]
        return dict(seen = len(k), step_s_median = round(statistics.median(d), 2) if d else None, step_s_min = round(min(d), 2) if d else None, step_s_max = round(max(d), 2) if d else None)
def cell(name, need_min):
    def run(f):
        if left() < need_min: R["cells"][name] = {"skipped": f"{left():.0f} min left, {need_min} wanted"}; print(name, "SKIPPED", flush = True); save(); return
        x = R["cells"][name] = {"disk_free_gb": disk(), "ram_free_gb": ram()}; t = time.time(); n = lp.stat().st_size
        try: f(x)
        except Exception as e: x["error"] = f"{type(e).__name__}: {str(getattr(e, 'body', e))[:1200]}"
        x["cell_s"] = round(time.time() - t, 1); L = log_from(n)
        x["said"] = [l for l in L if "unauthenticated requests" not in l and re.search(r"guidance|cfg|distill|\bWARN|\bERROR|\"level\": \"(warning|error)|sd-cli|sd-server|sd_cpp|generation_result|sampling completed|total params", l, re.I)][-70:]
        print(name, json.dumps({k: v for k, v in x.items() if k not in ("said", "argv", "plan", "status")})[:1500], flush = True); save()
    return run
def loaded(x, kind, repo, file, engine = None, **b):
    f = {"model_path": repo, "gguf_filename": file, "model_kind": "gguf", **({"engine": engine} if engine else {}), **b}
    q = c.post(f"/api/inference/{kind}/download-plan", f); x["plan"] = {e["repo_id"]: [round(e["bytes"] / 1e9, 2), len(e["files"])] for e in q["entries"]}; want = {e["repo_id"] + "/" + n for e in q["entries"] for n in e["files"]}; before = set(cached()); t = time.time()
    s = getattr(c, kind + "_load")(repo, timeout = max(300, (left() - 8) * 60), **{k: v for k, v in f.items() if k != "model_path"}); x["load_s_with_download"] = round(time.time() - t, 1); new = set(cached()) - before
    x["fetched_gb"] = round(sum(cached()[k] for k in new) / 1e9, 1); x["fetched_beside_plan"] = sorted(new - want)[:12]; x["planned_not_here"] = sorted(want - set(cached()))[:12]
    x["status"] = {k: s.get(k) for k in ("repo_id", "base_repo", "family", "engine", "device", "dtype", "speed_mode", "offload_policy", "transformer_quant", "text_encoder_quant", "attention_backend", "sd_cpp_accelerator", "accelerator", "build") if k in s}; return s
def picture(x, name, prompt, **k):
    from PIL import Image; import numpy as np
    y = x.setdefault("pictures", {})[name] = {}; t = time.time(); st = Steps(c.images_generate_progress)
    try:
        j = c.images_generate(prompt, timeout = max(300, left() * 60 + 240), **k); y["s"] = round(time.time() - t, 1); g = j["images"][0]; d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); f = out.with_name(f"r45h_{name}.png"); im.save(f)
        v = np.asarray(im).astype("float32"); y.update(size = im.size, std = round(float(v.std()), 1), mean = round(float(v.mean()), 1), sha = hashlib.sha256(im.tobytes()).hexdigest()[:12], made_with = {q: g.get(q) for q in ("steps", "guidance", "seed", "engine", "width", "height") if q in g})
    except Exception as e: y["error"] = f"{type(e).__name__}: {str(getattr(e, 'body', e))[:900]}"; y["s"] = round(time.time() - t, 1)
    y.update(st.end()); x["argv"] = st.argv or x.get("argv"); print("  picture", name, json.dumps(y), flush = True); save(); return f if "sha" in y else None
def clip(x, name, prompt, **k):
    import av, numpy as np; from PIL import Image
    y = x.setdefault("clips", {})[name] = {}; t = time.time(); st = Steps(c.video_generate_progress)
    try:
        c.video_generate(prompt, **k); q = c.video_wait(timeout = max(300, left() * 60 + 240)); y["s"] = round(time.time() - t, 1); d = c.video_file(q["video"]["id"]); f = out.with_name(f"r45h_{name}.mp4"); f.write_bytes(d)
        with av.open(io.BytesIO(d)) as z: v = [fr.to_ndarray(format = "rgb24") for fr in z.decode(video = 0)]; y["fps"] = float(z.streams.video[0].average_rate)
        y.update(frames = len(v), size = (v[0].shape[1], v[0].shape[0]), std = round(float(np.stack(v).std()), 1), moves = round(float(np.abs(np.diff(np.stack(v).astype("float32"), axis = 0)).mean()), 2))
        i = [round(m * (len(v) - 1) / 8) for m in range(9)]; h, w = v[0].shape[:2]; s = Image.new("RGB", (3 * w, 3 * h))
        for m, n in enumerate(i): s.paste(Image.fromarray(v[n]), ((m % 3) * w, (m // 3) * h))
        s.save(out.with_name(f"r45h_{name}_frames.png"))
        with av.open(io.BytesIO(d)) as z:
            if z.streams.audio:
                r = z.streams.audio[0]; w_ = np.concatenate([fr.to_ndarray().astype("float32").reshape(-1, fr.samples) if fr.format.is_planar else fr.to_ndarray().astype("float32").reshape(fr.samples, -1).T for fr in z.decode(r)], axis = 1).mean(0); y["sound"] = dict(rate = r.rate, s = round(len(w_) / r.rate, 2), rms = round(float(np.sqrt((w_ ** 2).mean())), 5), peak = round(float(np.abs(w_).max()), 4))
            else: y["sound"] = None
    except Exception as e: y["error"] = f"{type(e).__name__}: {str(getattr(e, 'body', e))[:900]}"; y["s"] = round(time.time() - t, 1)
    y.update(st.end()); print("  clip", name, json.dumps(y), flush = True); save()
def watchdog():
    """The results are kept also when a download or a render does not end."""
    while left() > -6: time.sleep(5)
    R["error"] = "stopped: time is over"; save()
    with contextlib.suppress(Exception): out.with_name("r45h_server.log").write_text("\n".join(log_from(0)), encoding = "utf-8")
    with contextlib.suppress(Exception): os.killpg(srv.pid, signal.SIGKILL)
    os._exit(0)
def drop(*repos):
    for r in repos: shutil.rmtree(HUB / ("models--" + r.replace("/", "--")), ignore_errors = True)
def free():
    for k in ("images", "video"):
        with contextlib.suppress(Exception): c.post(f"/api/inference/{k}/unload")
POT = "a blue ceramic teapot on a wooden table beside a window, morning light, photograph"; ENG = (("torch", "diffusers"), ("native", "sd_cpp"))
TRAIN = "A steam train crosses a stone bridge in a green valley, white smoke rises, the wheels clatter loudly and the whistle blows"
GET = """import sys, time; from huggingface_hub import hf_hub_download
for x in sys.argv[1:]:
    r, f = x.split("|"); t = time.time()
    for i in range(12):
        try: hf_hub_download(r, f, token = False); print("got", x, round(time.time() - t), "s", flush = True); break
        except Exception as e: print("again", x, repr(e)[:200], flush = True); time.sleep(5)
    else: sys.exit(1)
"""
class beside:
    """The files of a plan, one after the other and at low priority, while the card draws"""
    def __init__(self, pick):
        q = c.images_download_plan(pick[0], gguf_filename = pick[1], model_kind = "gguf", engine = "diffusers"); self.R = {"gb": round(sum(e["bytes"] for e in q["entries"]) / 1e9, 1)}; self.t = time.time()
        self.p = subprocess.Popen(["nice", "-n", "19", sys.executable, "-c", GET, *[e["repo_id"] + "|" + n for e in q["entries"] for n in e["files"]]], env = env, stdout = open(tmp / "beside.log", "w"), stderr = subprocess.STDOUT)
    def done(self): return self.p.poll() == 0
    def wait(self, over):
        while self.p.poll() is None and not over(): time.sleep(2)
        if self.p.poll() is None: self.p.kill()
        self.R.update(ended = self.p.poll(), s = round(time.time() - self.t), said = (tmp / "beside.log").read_text(errors = "replace").splitlines()[-30:])
def base_model(short, repo, file, guidance, need, second = True, steps = 20):
    for tag, engine in ENG:
        @cell(f"{short}_{tag}", need)
        def _(x):
            loaded(x, "images", repo, file, engine); picture(x, f"{short}_{tag}", POT, width = 1024, height = 1024, steps = steps, guidance = guidance, seed = 7)
            if second: picture(x, f"{short}_{tag}_guidance1", POT, width = 1024, height = 1024, steps = steps, guidance = 1.0, seed = 7)
        free()
def edit(short, repo, file, steps, need):
    src = base64.b64encode((H / "teapot.png").read_bytes()).decode()
    for tag, engine in ENG:
        @cell(f"{short}_{tag}", need)
        def _(x): loaded(x, "images", repo, file, engine); picture(x, f"{short}_{tag}", "Change the color of the teapot to bright red. Keep everything else the same.", width = 1024, height = 1024, steps = steps, guidance = 4.0, seed = 7, init_image = src)
        free()
def ltx(short, file, need):
    @cell(short, need)
    def _(x): loaded(x, "video", "unsloth/LTX-2-GGUF", file); clip(x, short, "A steam train crosses a stone bridge in a green valley, white smoke rises, the wheels clatter loudly and the whistle blows", width = 768, height = 512, num_frames = 49, steps = 40, guidance = 4.0, seed = 7)
    free()
try:
    be = Path(a.checkout).resolve() / "studio" / "backend"
    with socket.socket() as q: q.bind(("127.0.0.1", 0)); port = q.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = str(be)), stdout = open(lp, "w"), stderr = subprocess.STDOUT, start_new_session = True); c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 1800)
    for _ in range(600):
        if srv.poll() is not None: raise RuntimeError(f"server ended {srv.returncode}")
        try: c.health(); break
        except Exception: time.sleep(1)
    threading.Thread(target = watchdog, daemon = True).start(); c.login(); R["disk_free_gb"], R["ram_free_gb"] = disk(), ram()
    with contextlib.suppress(Exception): R["offers"] = [(r["offers"], [m for m in r["models"] if re.search("flux.2|image-edit|ltx-2", m)]) for r in c.get("/api/system").get("media_offers") or []]
    if a.plan == "a":
        base_model("klein4b", "unsloth/FLUX.2-klein-base-4B-GGUF", "flux-2-klein-base-4b-Q4_K_M.gguf", 5.0, 5); drop("unsloth/FLUX.2-klein-base-4B-GGUF", "unsloth/FLUX.2-klein-base-4B", "unsloth/Qwen3-4B-GGUF")
        base_model("klein9b", "unsloth/FLUX.2-klein-base-9B-GGUF", "flux-2-klein-base-9b-Q4_K_M.gguf", 5.0, 12, second = False)
    elif a.plan == "c":
        DEV = ("unsloth/FLUX.2-dev-GGUF", "flux2-dev-Q4_K_M.gguf"); side = None
        @cell("ltx2_q4", 15)
        def _(x):
            global side
            loaded(x, "video", "unsloth/LTX-2-GGUF", "ltx-2-19b-dev-Q4_K_M.gguf"); side = beside(DEV); k = dict(width = 768, height = 512, num_frames = 49, steps = 40, guidance = 4.0)
            clip(x, "ltx2_q4", TRAIN, seed = 7, **k)
            if not side.done(): clip(x, "ltx2_q4_seed8", TRAIN, seed = 8, **k)
        free(); side = side or beside(DEV); side.wait(lambda: left() < 9); R["beside"] = side.R; save(); print("beside", json.dumps(side.R), flush = True); drop("unsloth/LTX-2-GGUF", "unsloth/LTX-2-FP8")
        if side.done():
            n = 20 if left() > 20 else 10
            for tag, engine, need in (("torch", "diffusers", 9), ("native", "sd_cpp", 45)):
                @cell("dev_" + tag, need)
                def _(x): loaded(x, "images", *DEV, engine); picture(x, "dev_" + tag, POT, width = 1024, height = 1024, steps = n, guidance = 4.0, seed = 7)
                free()
        else: R["cells"]["dev_torch"] = {"skipped": "the download did not end in time"}
    else:
        edit("edit2509", "unsloth/Qwen-Image-Edit-2509-GGUF", "qwen-image-edit-2509-Q4_K_M.gguf", 20, 15); drop("unsloth/Qwen-Image-Edit-2509-GGUF")
        ltx("ltx2_q4", "ltx-2-19b-dev-Q4_K_M.gguf", 15); ltx("ltx2_udq2", "ltx-2-19b-dev-UD-Q2_K_XL.gguf", 12); drop("unsloth/LTX-2-GGUF", "unsloth/LTX-2-FP8")
        edit("edit", "unsloth/Qwen-Image-Edit-GGUF", "qwen-image-edit-Q4_K_M.gguf", 20, 25); drop("unsloth/Qwen-Image-Edit-GGUF", "unsloth/Qwen-Image-FP8", "unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "unsloth/Qwen-Image-Edit-2511")
        base_model("dev", "unsloth/FLUX.2-dev-GGUF", "flux2-dev-Q4_K_M.gguf", 4.0, 40, second = False)
    R["done"] = True
except Exception as e: R["error"] = repr(e)[:900]; print("ERROR", R["error"], flush = True)
finally:
    if srv is not None:
        for s in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(Exception): os.killpg(srv.pid, s); srv.wait(60); break
    with contextlib.suppress(Exception): R["engine_logs"] = {f.name: [l[:300] for l in f.read_text(errors = "replace").splitlines() if re.search("guidance|cfg|distill|WARN|ERROR", l) and pw not in l][-40:] for f in home.rglob("*sd*.log")}
    if lp.exists(): out.with_name("r45h_server.log").write_text("\n".join(log_from(0)), encoding = "utf-8")
R["min"] = round((time.time() - T0) / 60, 1); save(); print("done", R["min"], "min", flush = True); os._exit(0)
