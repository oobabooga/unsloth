#!/usr/bin/env python3
"""MiniMax-H3 rendered on the processor: memory the engine needs and seconds, through Studio's own server without PyTorch."""
import argparse, io, json, os, re, secrets, socket, subprocess, sys, threading, time, uuid
from pathlib import Path
H = Path(__file__).resolve().parent / "r39c_h3"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--steps", type = int, default = 2)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "steps": a.steps}
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r39c_h3"; home = tmp / ("home_" + a.state); home.mkdir(parents = True, exist_ok = True); pw = "r39c-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_SD_CPP_WINDOWS_ROCM = "0")
REPO = "unsloth/MiniMax-H3-GGUF"; GGUF = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"
FILES = [GGUF, "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", "vae/official/minimax_h3_video_vae_fp16.safetensors", "vae/official/minimax_h3_audio_vae_fp32.safetensors"]
PROMPT = 'A small wooden boat drifts on a calm lake at sunrise.'


def clip_facts(data):
    import av, numpy as np
    with av.open(io.BytesIO(data)) as c:
        px = [f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)]
    d = {"frames": len(px), "size": [px[0].shape[1], px[0].shape[0]], "picture_std": round(float(px[len(px) // 2].std()), 1), "motion": round(float(np.mean([np.abs(x.astype(int) - y).mean() for x, y in zip(px[::10], px[10::10])])), 2)}
    with av.open(io.BytesIO(data)) as c:
        d["audio_streams"] = len(c.streams.audio)
        if c.streams.audio:
            s = c.streams.audio[0]; g = av.AudioResampler(format = "flt", layout = "mono", rate = 16000)
            x = np.concatenate([q.to_ndarray().reshape(-1) for f in c.decode(audio = 0) for q in g.resample(f)]); e = np.sqrt((x[: len(x) // 800 * 800].reshape(-1, 800) ** 2).mean(1)); db = lambda v: round(20 * float(np.log10(max(1e-6, v))), 1)
            d.update(audio_rate = s.rate, audio_s = round(len(x) / 16000, 2), rms_db = db(float(np.sqrt((x ** 2).mean()))), peak = round(float(np.abs(x).max()), 3), loud_db = db(float(np.percentile(e, 90))), quiet_db = db(float(np.percentile(e, 10))))
    return d


def watch(pid):
    import psutil
    m = r["memory"] = {}; t0 = time.time(); G = 1 << 30; line = r["timeline"] = []
    while True:
        try:
            for q in psutil.Process(pid).children(recursive = True):
                n = q.name().lower()
                if not n.startswith("sd-"): continue
                i = q.memory_info(); own = i.private if hasattr(i, "private") else next(int(l.split()[1]) * 1024 for l in open(f"/proc/{q.pid}/status") if l.startswith("RssAnon")); e = m.setdefault(n, {})
                for k, v in (("own", own), ("rss", i.rss)): e[k + "_peak_gib"] = max(e.get(k + "_peak_gib", 0), round(v / G, 2))
                io_ = q.io_counters(); e["read_gib"] = round(io_.read_bytes / G, 2); e["argv"] = [Path(x).name if os.sep in x else x for x in q.cmdline()][:60]
                if not line or time.time() - t0 - line[-1][0] > 30: line.append([round(time.time() - t0), round(own / G, 2), round(i.rss / G, 2), round(psutil.virtual_memory().available / G, 1)])
        except Exception as e: r["watch_error"] = repr(e)[:200]
        time.sleep(2)


def ask(c, name, inputs):
    from studio_client import StudioError
    t = time.time(); x = r.setdefault("asks", {})[name] = {}
    try:
        x["answer"] = c.video_generate(PROMPT, width = 864, height = 480, num_frames = 124, fps = 24, steps = a.steps, seed = 5, request_id = uuid.uuid4().hex, **inputs); x["status"] = 200
        rec = c.video_wait(timeout = 2400, poll = 2)["video"]; data = c.video_file(rec["id"]); out.with_name(f"{a.state}_{name}.mp4").write_bytes(data); x.update(clip_facts(data)); x["done"] = True
    except StudioError as e: x.setdefault("status", e.status); x["error"] = str(e.detail)[:600]
    except Exception as e: x["error"] = repr(e)[:600]
    x["s"] = round(time.time() - t, 1); print(name, json.dumps(x), flush = True); save()


def main():
    be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
    if a.state == "base": r["skipped"] = True; return
    for f in FILES:
        if list((tmp / "hf/hub").glob("models--*/snapshots/*/" + f)): continue
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", REPO, "--allow", f, "--limit-min", "25"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True)
        r.setdefault("fetch", []).append([f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()
    from studio_client import StudioClient
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    lp = tmp / f"server_{a.state}.log"
    srv = subprocess.Popen([sys.executable, str(H / "light_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be)]), UNSLOTH_STUDIO_PASSWORD = pw), stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login()
        for i in range(4):  # the engine's own download can meet GitHub's limit for the runner's address
            t = time.time()
            try: c.video_load(REPO, gguf_filename = GGUF, model_kind = "gguf", timeout = 1500); r["load_s"] = round(time.time() - t, 1); r.pop("load_error", None); break
            except Exception as e: r["load_error"] = str(getattr(e, "detail", e))[:800]; print("load", r["load_error"], flush = True); save(); time.sleep(60)
        s = c.video_status(); r["model"] = {k: s.get(k) for k in ("loaded", "engine", "device", "model_kind", "h3_task", "gguf_variant", "supports_references")}; print(r["model"], flush = True); save()
        threading.Thread(target = watch, args = (srv.pid,), daemon = True).start()
        if s.get("loaded"): ask(c, "clip", {})
    finally:
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: srv.kill()
        srv.wait(60)
        L = [l[:900] for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if pw not in l and "assword" not in l]
        r["torch_found"] = next((l.split(":")[1].strip() == "True" for l in L if l.startswith("LIGHT torch")), None)
        r["events"] = [l for l in L if re.search(r"LIGHT|sd-cli|sd-server|sd_cpp|Vulkan|ref.?video|ref.?audio|No module named|completed|taking|buffer size|s/it|repack|mmap|processor|Error|error", l)][-160:]; r["log_tail"] = L[-60:]; save()


try: main()
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
