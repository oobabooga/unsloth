#!/usr/bin/env python3
"""MiniMax-H3 "From references" with a spoken reference video from two smaller files, through Studio's own server without PyTorch."""
import argparse, base64, io, json, os, re, secrets, shutil, socket, subprocess, sys, time, uuid
from pathlib import Path
H = Path(__file__).resolve().parent / "r38sq"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--steps", type = int, default = 20); p.add_argument("--cells", default = "a_q2_enc4,b_q3_enc2")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "steps": a.steps}
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r38sq"; home = tmp / ("home_" + a.state); home.mkdir(parents = True, exist_ok = True); pw = "r38s-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_SD_CPP_WINDOWS_ROCM = "0")
REPO = "unsloth/MiniMax-H3-GGUF"; VAES = ["vae/official/minimax_h3_video_vae_fp16.safetensors", "vae/official/minimax_h3_audio_vae_fp32.safetensors"]
# steps None: the request names none and Studio takes its own default
R, T, E2, E4 = "minimax_h3_ref2va_pruned-", "minimax_h3_fl2va_pruned-", "qwen3vl_32b_minimax_h3-Q2_K_M.gguf", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
ALL = {"a_q2_enc4": (R + "Q2_K.gguf", E4), "b_q3_enc2": (R + "Q3_K.gguf", E2), "c_text_q2": (T + "Q2_K.gguf", E2), "d_picture_q2": (R + "Q2_K.gguf", E2)}
CELLS = [(n, *ALL[n], 20, 1) for n in a.cells.split(",")]; TE = tmp / "encoder.txt"; env["R40V_TE_FILE"] = str(TE)
PROMPT = 'The small robot from <Video 1> stands in a sunny garden, looks at the camera, moves its mouth and says in a clear voice: "Good morning everybody, welcome to my garden."'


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


def ask(c, name, inputs, steps, seed):
    from studio_client import StudioError
    t = time.time(); x = r.setdefault("asks", {})[name] = {}
    try:
        x["answer"] = c.video_generate(PROMPT.replace("<Video 1>", "<Picture 1>") if "reference_images" in inputs else PROMPT if inputs else PROMPT.replace("small robot from <Video 1>", "small grey and blue robot"), width = 864, height = 480, num_frames = 124, fps = 24, steps = steps, seed = seed, request_id = uuid.uuid4().hex, **inputs); x["status"] = 200
        rec = c.video_wait(timeout = 3400, poll = 2)["video"]; x["steps_used"] = rec.get("steps"); data = c.video_file(rec["id"]); out.with_name(f"{a.state}_{name}.mp4").write_bytes(data); x.update(clip_facts(data)); x["done"] = True
    except StudioError as e: x.setdefault("status", e.status); x["error"] = str(e.detail)[:600]
    except Exception as e: x["error"] = repr(e)[:600]
    x["s"] = round(time.time() - t, 1); print(name, json.dumps(x), flush = True); save()


def fetch(files):
    for f in files:
        if list((tmp / "hf/hub").glob("models--*/snapshots/*/" + f)): continue
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", REPO, "--allow", f, "--limit-min", "25"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True)
        r.setdefault("fetch", []).append([f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()
    r.setdefault("free_gb", []).append(round(shutil.disk_usage(tmp).free / 1e9, 1)); save()


def main():
    be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
    r["branch_code"] = "_resample_h3_audio_numpy" in (be / "core/inference/video_minimax_h3.py").read_text(encoding = "utf-8")
    if a.state == "base": r["skipped"] = True; return
    # The encoder is chosen here, not by the name of the video file, to tell the two apart.
    src = be / "core/inference/video_minimax_h3.py"; x = src.read_text(encoding = "utf-8"); old = 'return H3_QWEN_Q2 if "-q2_" in transformer_filename.lower() else H3_QWEN_Q4'
    assert x.count(old) == 1; src.write_text(x.replace(old, 'return open(__import__("os").environ["R40V_TE_FILE"]).read().strip()'), encoding = "utf-8")
    fetch(VAES)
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
        try: r["listing_default"] = c.get("/api/hub/gguf-variants", params = {"repo_id": REPO}).get("default_variant")
        except Exception as e: r["listing_default"] = repr(e)[:200]
        print("listing default", r["listing_default"], flush = True); save()
        url = "data:video/mp4;base64," + base64.b64encode((H / "robot.mp4").read_bytes()).decode()
        for name, gguf, te, steps, seed in CELLS:
            TE.write_text(te); fetch([gguf, te]); m = r.setdefault("models", {})[name] = {}
            for i in range(4):  # the engine's own download can meet GitHub's limit for the runner's address
                t = time.time()
                try: c.video_load(REPO, gguf_filename = gguf, model_kind = "gguf", timeout = 1500); m["load_s"] = round(time.time() - t, 1); m.pop("load_error", None); break
                except Exception as e: m["load_error"] = str(getattr(e, "detail", e))[:800]; print("load", m["load_error"], flush = True); save(); time.sleep(60)
            m["encoders_on_disk"] = sorted({x.name for x in (tmp / "hf/hub").glob("models--*/snapshots/*/qwen3vl*")}); q = c.video_status(); m.update({k: q.get(k) for k in ("loaded", "engine", "device", "h3_task", "gguf_variant", "defaults")}); print(name, m, flush = True); save()
            if q.get("loaded"): ask(c, name, {} if name == "c_text_q2" else {"reference_images": ["data:image/png;base64," + base64.b64encode((H / "robot.png").read_bytes()).decode()]} if name == "d_picture_q2" else {"reference_videos": [{"video": url, "trim_start_seconds": 0.0, "trim_end_seconds": 2.4}]}, steps, seed)
            try: c.post("/api/inference/video/unload", {})
            except Exception as e: m["unload"] = repr(e)[:200]
            time.sleep(5)
            for f in [q for n in (te,) for q in (tmp / "hf/hub").glob("models--*/snapshots/*/" + n)]:
                try: b = f.resolve(); f.unlink(); b.exists() and b.unlink()
                except OSError as e: m["not_deleted"] = repr(e)[:200]
            save()
    finally:
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: srv.kill()
        srv.wait(60)
        L = [l[:900] for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if pw not in l and "assword" not in l]
        r["torch_found"] = next((l.split(":")[1].strip() == "True" for l in L if l.startswith("LIGHT torch")), None)
        r["events"] = [l for l in L if re.search(r"LIGHT|sd-cli|sd-server|sd_cpp|Vulkan|ref.?video|ref.?audio|No module named|sampling completed|Error|error", l)][:120]; r["log_tail"] = L[-60:]; save()


try: main()
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
