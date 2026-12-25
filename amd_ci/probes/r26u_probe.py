#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: LTX-2.5 distilled (D) and dev (V) GGUF at several Guidance values, tree B (merge base) against H (change).
An arm = model + tree + number; number 0 only loads (it brings the download). Every clip: hash of the pictures, hash of the sound, level, peak; at the end CLAP scores of the sound."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r26u"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "DB0,DH1,DB1,VB0,VB1,VH1,VB2")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R26U_LIMIT_MIN", "160")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r26u"; tmp.mkdir(parents = True, exist_ok = True); pw = "r26u-" + secrets.token_hex(8); homes = set()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update(HF_HOME = env["HF_HOME"], HF_HUB_CACHE = env["HF_HUB_CACHE"])
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
FILE = {"D": "distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf", "V": "ltx-2.5-22b-dev-Q4_K_M.gguf"}
P = [("A wooden sailing boat leans into the wind on a bright blue bay, spray over the bow. Orchestral background music plays over the sound of waves and gulls.", "waves and seagulls"),
     ("Rain falls on a quiet city street at night, neon reflections ripple in the puddles. A slow jazz piano plays over the patter of rain.", "rain falling on a street"),
     ("A campfire burns beside a mountain lake at night, embers rise towards the stars. Soft acoustic guitar music plays over the crackling wood and crickets.", "a crackling fire and crickets"),
     ("A yellow tram climbs a steep cobbled street between tiled houses. Cheerful accordion music plays over the bell and the grinding wheels.", "a tram bell and grinding wheels")]
NEG = {"m": "background music, melody, instruments, singing", "n": "wind, waves, gulls, rain, crackling fire, crickets, bells, wheels, street noise, ambient noise", "": None}
d = lambda i, g, n: (i, g, n, 8, 121); v = lambda i: (i, 1.0, "", 30, 73); short = (0, None, "", 2, 73)   # prompt, guidance, negative, steps, frames
CLIPS = {"DH1": [d(0, 1.0, "m")] + [d(i, 3.0, n) for i in range(4) for n in "mn"] + [d(i, 1.0, "m") for i in (1, 2, 3)], "DB1": [d(0, 1.0, "m")] + [d(i, 3.0, n) for i in range(4) for n in "mn"],
         "VB1": [short, v(0), v(1)], "VH1": [short, v(0), v(1), v(2)], "VB2": [v(2)]}
KEEP = re.compile(r"R26U|transformer_quant|\.loaded|out of memory|OutOfMemory|load_failed|offload|ltx25|race|Traceback|refus", re.I)


def sound(f, rate = None):
    import av, numpy as np
    with av.open(str(f)) as c:
        s = c.streams.audio[0]; rs = av.AudioResampler(format = "fltp", layout = "mono", rate = rate) if rate else None; got = []
        for fr in c.decode(s): got += [z.to_ndarray() for z in rs.resample(fr)] if rs else [fr.to_ndarray()]
        if rs: got += [z.to_ndarray() for z in rs.resample(None)]
    return np.concatenate(got, -1).astype("float32")


def measure(f):
    import av, numpy as np
    h = hashlib.sha256()
    with av.open(str(f)) as c:
        for fr in c.decode(video = 0): h.update(fr.to_ndarray(format = "rgb24").tobytes())
    x = sound(f); return {"px": h.hexdigest()[:16], "pcm": hashlib.sha256(x.tobytes()).hexdigest()[:16], "peak": round(float(np.abs(x).max()), 4), "clipped": float((np.abs(x) >= 0.999).mean()), "rms_db": round(float(20 * np.log10(max(1e-9, float(np.sqrt((x ** 2).mean()))))), 1)}


def clip(c, x, spec):
    i, g, n, steps, frames = spec; t = time.time(); k = {"p": i, "guidance": g, "neg": n, "steps": steps, "marks": []}; x["clips"].append(k); last = None
    c.video_generate(P[i][0], negative_prompt = NEG[n], guidance = g, steps = steps, width = 768, height = 512, num_frames = frames, seed = 1234 + i)
    while True:
        q = c.video_generate_progress(timeout = 300); now = time.time() - t; m = (q.get("phase"), q.get("step"), q.get("total_steps"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.25)
    k["s"] = round(time.time() - t, 2)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    f = out.with_name(f"{x['arm']}_p{i}_g{g}_{n or '0'}_s{steps}.mp4"); f.write_bytes(c.video_file(q["video"]["id"])); k["file"] = f.name; k["recorded_guidance"] = q["video"].get("guidance"); k.update(measure(f)); print(x["arm"], json.dumps({z: k[z] for z in k if z != "marks"}), flush = True); save()


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(200)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    if (time.time() - T0) / 60 > LIM: r["runs"].append({"arm": arm, "error": "time limit"}); save(); return
    fetching = arm.endswith("0"); before = hubpin.cache_state(); x = {"arm": arm, "at_min": round((time.time() - T0) / 60, 1), "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{arm[1]}"; new = uh not in homes; homes.add(uh); (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start() if fetching else hubpin.HUB, PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), **({"UNSLOTH_STUDIO_PASSWORD": pw} if new else {}))
    srv = subprocess.Popen([sys.executable, str(H / "runu.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.video_load("unsloth/LTX-2.5-GGUF", timeout = 2400 if fetching else 900, poll = 0.3, gguf_filename = FILE[arm[0]]); ld = round(time.time() - t, 2); st = c.video_status()
        x["load"] = {"s": ld, "status": {k: z for k, z in st.items() if k in ("repo_id", "gguf_filename", "base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_optims", "defaults", "ltx25_fused_guidance", "vram")}}; print(arm, json.dumps(x["load"])[:1200], flush = True); save()
        for spec in CLIPS.get(arm, []): clip(c, x, spec)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); now = hubpin.cache_state(); x["fetched_mib"] = round((sum(z["bytes"] for z in now.values()) - sum(z["bytes"] for z in before.values())) / 2**20, 1)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["renders"] = [json.loads(l.split("R26U ", 1)[1]) for l in L if "R26U {" in l]; x["events"] = [l[:300] for l in L if KEEP.search(l) and "R26U {" not in l][:60]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


def clap():
    """Cosine of each sound to "music" and to the natural sound of its prompt (CPU)."""
    os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1"); import torch
    from huggingface_hub import snapshot_download
    from transformers import ClapModel, ClapProcessor
    d = snapshot_download("laion/clap-htsat-unfused"); m, pr = ClapModel.from_pretrained(d).eval(), ClapProcessor.from_pretrained(d); un = lambda z: torch.nn.functional.normalize(getattr(z, "pooler_output", z), dim = -1)
    texts = ["music playing", "a melody played on instruments"] + [q[1] for q in P] + [q[0] for q in P]
    with torch.inference_mode():
        T = un(m.get_text_features(**pr.tokenizer(texts, return_tensors = "pt", padding = True)))
        for x in r["runs"]:
            for k in x["clips"]:
                if "file" not in k: continue
                f = pr.feature_extractor(sound(out.with_name(k["file"]), 48000)[0], sampling_rate = 48000, return_tensors = "pt"); s = (un(m.get_audio_features(**f)) @ T.T)[0]
                k["clap"] = {"music": round(float(s[:2].mean()), 4), "nature": round(float(s[2 + k["p"]]), 4), "prompt": round(float(s[6 + k["p"]]), 4)}


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["versions"] = {}
    from importlib.metadata import version
    for n in ("diffusers", "transformers", "torchao", "peft"):
        try: r["versions"][n] = version(n)
        except Exception as e: r["versions"][n] = repr(e)[:80]
    print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "ltx2_dev_guidance_kwargs" in (z / "core/inference/video_ltx25.py").read_text(encoding = "utf-8") for k, z in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        for part in a.order.split(","):
            if part[0] in r.get("dead", []): r["runs"].append({"arm": part, "clips": [], "error": "its files did not load"}); continue
            serve(part, base if part[1] == "B" else head)
            if part.endswith("0") and r["runs"][-1].get("error"): r.setdefault("dead", []).append(part[0])
        try: clap()
        except Exception as e: r["clap_error"] = repr(e)[:600]; print("clap", r["clap_error"], flush = True)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
