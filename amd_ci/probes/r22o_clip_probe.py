#!/usr/bin/env python3
"""MiniMax-H3 "From references", INT8: GPU memory of the denoiser per row of its sequence, without and with 1080p reference videos (Studio of main), and one clip with the change."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r22o"; sys.path.insert(0, str(HERE))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--head"); p.add_argument("--python", default = sys.executable); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R22O_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("R22O_TMP") or "/tmp") / "r22o"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22o-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = os.environ.get("R22O_HF") or str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
KEEP = re.compile(r"h3_|video\.loaded|out of memory|OutOfMemory|load_failed|offload|resident|int8|refus", re.I); GB = 1e9


def mp4(size):
    """Our own 5 s clip of a fox as the reference video, as it is (480p) or scaled to 1080p."""
    b = (HERE / "ref.mp4").read_bytes()
    if size == "1080":
        import av
        o_ = io.BytesIO()
        with av.open(io.BytesIO(b)) as i, av.open(o_, "w", format = "mp4") as o:
            s = o.add_stream("mpeg4", rate = 24); s.width, s.height, s.pix_fmt, s.bit_rate = 1920, 1080, "yuv420p", 16_000_000
            for f in i.decode(video = 0):
                for q in s.encode(av.VideoFrame.from_ndarray(f.reformat(1920, 1080, format = "rgb24").to_ndarray(), format = "rgb24")): o.mux(q)
            for q in s.encode(): o.mux(q)
        b = o_.getvalue()
    return {"video": base64.b64encode(b).decode()}


def clip(c, x, name, mem, frames = 124, steps = 2, videos = (), images = (), stop_after = 0):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    n0 = len(mem.read_text().splitlines()) if mem.exists() else 0; t = time.time(); phases = []
    k = {"name": name, "frames": frames, "steps": steps, "videos": len(videos)}; x["clips"].append(k)
    try:
        c.video_generate("The red fox of <Video 1> trots along a sandy beach at sunset, gentle waves, warm light, faint sound of the sea" if videos else "a red fox walks through fresh snow, soft morning light", width = 864, height = 480, num_frames = frames, steps = steps, seed = 1, **({"reference_videos": list(videos)} if videos else {}), **({"reference_images": list(images)} if images else {}))
        while True:
            q = c.video_generate_progress(timeout = 120)
            if not phases or phases[-1][1] != q.get("phase"): phases.append([round(time.time(), 1), q.get("phase")])
            if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
            if stop_after and q.get("phase") == "encode" and not k.get("stop_sent") and time.time() - phases[-1][0] > stop_after: k["stop_sent"] = time.time(); c.video_cancel()
            if time.time() - t > 9300: raise SystemError("clip timeout")   # ends the server: a later clip would only watch this one
            time.sleep(0.3)
        if q.get("phase") != "completed": k["error"] = str(q.get("error"))[:600]
        else:
            d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm']}_{name}.mp4").write_bytes(d); k["mp4"] = hashlib.sha256(d).hexdigest()[:16]
        if k.get("stop_sent"): k["stop_took_s"] = round(time.time() - k.pop("stop_sent"), 2)
    except Exception as e: k["error"] = str(getattr(e, "detail", e))[:600]; k["fatal"] = isinstance(e, SystemError)
    k["s"] = round(time.time() - t, 1); L = [json.loads(l) for l in mem.read_text().splitlines()[n0:]] if mem.exists() else []
    k["forwards"] = [l for l in L if l["kind"].startswith("forward")]
    ends = [q[0] for q in phases[1:]] + [time.time() + 9]   # peak of every phase as the page names it
    k["phase_peaks_gb"] = [[ph, round(e - s, 1), round(max([l["peak"] for l in L if s <= l["t"] < e + 0.5 and "peak" in l] or [0]) / GB, 2)] for (s, ph), e in zip(phases, ends)]
    for f in k["forwards"]: f["kb_per_row"] = round((f["peak"] - f["before"]) / max(1, f["rows"]) / 1e3, 1)
    print("CLIP", x["arm"], name, k["s"], "s", k.get("error", "ok"), k["phase_peaks_gb"], "stop took", k.get("stop_took_s"), flush = True)
    for f in k["forwards"]: print("ROWS", x["arm"], name, {q: f.get(q) for q in ("rows", "video_text_audio", "before", "peak", "reserved", "denoiser_on_card", "s", "kb_per_row", "error")}, flush = True)
    save()
    if k.get("fatal"): raise RuntimeError("clip timeout: the clips after it were not run")


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(60); return
        except Exception: pass


def serve(arm, tree, body):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; mem = tmp / f"mem_{arm}.jsonl"; mem.unlink(missing_ok = True); srv = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(tree), R22O_MEM = str(mem), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    try:
        srv = subprocess.Popen([a.python, str(HERE / "run_measured.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); t = time.time(); st = c.video_load("MiniMaxAI/MiniMax-H3", timeout = 5400, poll = 0.5, h3_task = "ref2va") or {}
        x["load"] = {"s": round(time.time() - t, 1), **{k: st.get(k) for k in ("h3_task", "transformer_quant", "text_encoder_quant", "attention_backend", "offload_policy", "speed_optims", "memory_mode")}}; print("LOAD", arm, x["load"], flush = True); save(); body(c, x, mem)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if srv: time.sleep(1); stop(srv)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["events"] = [l[:420] for l in L if KEEP.search(l)][-90:]; print("EVENTS", arm, *x["events"][-45:], sep = "\n", flush = True)
        if mem.exists(): out.with_name(mem.name).write_bytes(mem.read_bytes())
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-30:]; print("ERROR", arm, x["error"], *x["log_tail"][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)


rc = 1
try:
    if a.state == "head":
        head = Path(a.head) if a.head else Path(a.checkout).resolve() / "studio" / "backend"; base = Path(a.base) if a.base else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "ROCM_STACKED_ENCODER" in (d / "core/inference/video_minimax_h3_vae.py").read_text(encoding = "utf-8") for k, d in (("head", head), ("base", base))}; assert r["trees"] == {"head": True, "base": False}, r["trees"]
        PLAN = (HERE / "clip_plan.txt").read_text().split(); r["plan"] = PLAN; size, steps, order = PLAN[0], int(PLAN[1]), PLAN[2]; v = mp4(size)
        for n, arm in enumerate(order):
            if arm in "DINO":   # D = main, latents kept; I = the change with main's latents; N, O = the same moved by 2e-6
                kept = tmp / "main_moments.pt"
                for q in ("R22O_DUMP", "R22O_LOAD", "R22O_NOISE"): env.pop(q, None)
                env.update({"D": {"R22O_DUMP": str(kept)}, "I": {"R22O_LOAD": str(kept)}, "N": {"R22O_LOAD": str(kept), "R22O_NOISE": "2e-6,0"}, "O": {"R22O_LOAD": str(kept), "R22O_NOISE": "2e-6,1"}}[arm])
                serve(f"{n}{dict(D = 'main_keep', I = 'change_mains_latents', N = 'change_moved_a', O = 'change_moved_b')[arm]}", base if arm == "D" else head, lambda c, x, mem: clip(c, x, f"ref{size}", mem, 124, 1 if arm == "D" else steps, videos = [v])); continue
            first_p = arm == "P" and "P" not in order[:n]
            def body(c, x, mem):
                if first_p: clip(c, x, "stop", mem, 124, 2, videos = [v], stop_after = 4)
                clip(c, x, f"ref{size}", mem, 124, steps, videos = [v])
                if first_p and size == "480": clip(c, x, "again", mem, 124, 1, videos = [v])   # same reference: the latents come from the cache
            tree = head if arm in "PE" else base
            if arm == "E":   # the change with its float32 form: only rounding differs from main
                import shutil
                tree = tmp / "fp32" / "studio" / "backend"; shutil.copytree(head.parent, tree.parent, dirs_exist_ok = True, symlinks = True, ignore = shutil.ignore_patterns("node_modules", "frontend", "src-tauri")); f = tree / "core/inference/video_minimax_h3_vae.py"; t = f.read_text(encoding = "utf-8"); q = "fp16_encoder = LEVER_FP16_ENCODER in planned"; assert t.count(q) == 1; f.write_text(t.replace(q, "fp16_encoder = False"), encoding = "utf-8")
            serve(f"{n}{dict(P = 'patch', E = 'fp32', M = 'main')[arm]}", tree, body)
        c_ = [k for x in r["runs"] for k in x["clips"]]; r["rows"] = [len(k["forwards"]) for k in c_]; rc = 0 if c_ and all(k.get("mp4") for k in c_ if k["name"] != "stop") else 2
    else: rc = 0
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R22O_DONE", "rc", rc, r["min"], "min", r.get("error"), flush = True); sys.exit(rc if not a.checkout else 0)
