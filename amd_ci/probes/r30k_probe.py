#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: the full LTX-2.3 model, 6 prompts at 40 steps / Guidance 4 and at 30 / 3 (tree B, merge base); then tree H without any setting."""
import argparse, hashlib, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r30k"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--prompts", type = int, default = 6)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R30K_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r30k"; tmp.mkdir(parents = True, exist_ok = True); pw = "r30k-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
P = ["A red fox trots through fresh snow at the edge of a pine forest, morning light, the camera follows at low height.",
     "A woman in a yellow raincoat walks across a busy city crossing in the rain, umbrellas around her, neon signs reflect on the wet street.",
     "Close-up of a potter's hands shaping a clay bowl on a spinning wheel, warm workshop light, clay dust in the air.",
     "Aerial shot along a rocky coast at sunset, waves break against the cliffs, a small white lighthouse on the point.",
     "An old steam train crosses a stone viaduct in a green valley, white smoke drifts behind it, steady wide shot.",
     "A chef flips vegetables in a flaming pan in a restaurant kitchen, sparks and steam, handheld camera."][:a.prompts]


def frames(f):
    import av
    with av.open(str(f)) as c: return [fr.to_ndarray(format = "rgb24") for fr in c.decode(video = 0)]


def clip(c, x, i, steps, g, tag):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    t = time.time(); k = {"p": i, "tag": tag, "asked": [steps, g], "marks": []}; x["clips"].append(k); last = None
    c.video_generate(P[i], width = 768, height = 512, num_frames = 25, seed = 5150 + i, **({} if steps is None else {"steps": steps, "guidance": g}))
    while True:
        q = c.video_generate_progress(timeout = 300); now = time.time() - t; m = (q.get("phase"), q.get("step"), q.get("total_steps"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.25)
    k["s"] = round(time.time() - t, 2)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    f = out.with_name(f"p{i}_{tag}.mp4"); f.write_bytes(c.video_file(q["video"]["id"])); k["file"] = f.name; k["recorded"] = {z: q["video"].get(z) for z in ("guidance", "steps", "width", "height", "num_frames", "fps")}
    h = hashlib.sha256(); got = frames(f); [h.update(z.tobytes()) for z in got]; k.update(px = h.hexdigest()[:16], frames = len(got), shape = list(got[0].shape)); print(x["arm"], json.dumps({z: k[z] for z in k if z != "marks"}), flush = True); save()


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(200)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, fetching):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start() if fetching else hubpin.HUB, PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw)
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.video_load("unsloth/LTX-2.3-GGUF", timeout = 3000 if fetching else 1200, poll = 0.3, gguf_filename = "ltx-2.3-22b-dev-Q4_K_M.gguf"); st = c.video_status()
        x["load"] = {"s": round(time.time() - t, 2), "status": {k: z for k, z in st.items() if k in ("repo_id", "gguf_filename", "base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "defaults", "device")}}; print(arm, json.dumps(x["load"])[:1200], flush = True); save()
        if arm == "B":
            clip(c, x, 0, 4, 4.0, "warm")
            for i in range(len(P)):
                for s, g, tag in ((40, 4.0, "s40"), (30, 3.0, "s30"))[:: 1 if i % 2 == 0 else -1]: clip(c, x, i, s, g, tag)
        else: clip(c, x, 0, None, None, "none")
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    from importlib.metadata import version
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["versions"] = {}
    for n in ("diffusers", "transformers", "torchao", "peft"):
        try: r["versions"][n] = version(n)
        except Exception as e: r["versions"][n] = repr(e)[:80]
    print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "LTX23_DEV_DEFAULTS" in (z / "core/inference/video_families.py").read_text(encoding = "utf-8") for k, z in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        serve("B", base, True)
        if not r["runs"][-1].get("error"): serve("H", head, False)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
