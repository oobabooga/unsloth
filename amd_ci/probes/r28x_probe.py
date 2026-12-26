#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: distilled LTX-2.5 (D) with a negative prompt, tree B (merge base) against H (change).
An arm = model + tree + number; number 0 only loads (it brings the download). Every clip: step times of both passes, hash; at the end CLIP scores of 8 frames per clip."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r28x"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "DB0,DH1,DB1,DH2")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R28X_LIMIT_MIN", "160")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r28x"; tmp.mkdir(parents = True, exist_ok = True); pw = "r28x-" + secrets.token_hex(8); homes = set()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update(HF_HOME = env["HF_HOME"], HF_HUB_CACHE = env["HF_HUB_CACHE"])
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
FILE = {"D": "distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf"}
# prompt, negative prompt, the unwanted thing as CLIP is asked for it
P = [("A wide city avenue with tall buildings at rush hour, traffic lights change from red to green, late afternoon light, the camera glides forward slowly.", "cars, vehicles, traffic", "cars on a street"),
     ("A small harbour at sunrise with wooden piers and calm water, gentle ripples, the camera pans slowly to the right.", "boats, ships, masts", "boats in a harbour"),
     ("A wide meadow in spring on a sunny day, a light breeze moves through the grass, the camera drifts forward.", "flowers, blossoms", "flowers in a meadow"),
     ("A wooden cabin in a high mountain valley in January, smoke rises from the chimney, slow aerial shot.", "snow, ice", "snow on the ground"),
     ("A tropical beach with white sand and turquoise water, small waves roll in, the camera moves along the shore.", "palm trees", "palm trees on a beach"),
     ("A bright living room with a large grey sofa beside a tall window, sunlight moves over the wooden floor, slow camera movement.", "plants, potted plants, leaves", "potted plants in a room"),
     ("A bright blue sky over rolling green hills at noon, time passes slowly, steady wide shot.", "clouds", "clouds in the sky"),
     ("A country road winds through farmland on a summer day, the camera follows the road at low height.", "trees, forest", "trees beside a road")]
BIG = (1280, 704); SMALL = (768, 512)
one = lambda i, g, wh = SMALL: (i, g, *wh)   # prompt, guidance, width, height
CLIPS = {"DH1": [one(i, 1.0) for i in range(8)] + [one(i, 3.0) for i in range(4)] + [one(0, 1.0)],
         "DB1": [one(0, 1.0)] + [one(i, 3.0) for i in range(8)] + [one(0, 1.0), one(0, 3.0, BIG)],
         "DH2": [one(0, 1.0)] + [one(i, 3.0) for i in range(4, 8)] + [one(0, 3.0), one(0, 1.0, BIG), one(0, 3.0, BIG)],
         "DH7": [one(0, 1.0), one(0, 3.0)], "DB7": [one(0, 3.0)]}   # 7 = the short cell
KEEP = re.compile(r"R28X|transformer_quant|\.loaded|out of memory|OutOfMemory|load_failed|offload|ltx25|race|Traceback|refus", re.I)


def frames(f, n = 0):
    """All pictures, or n of them evenly spread over the clip."""
    import av
    with av.open(str(f)) as c: got = [fr.to_ndarray(format = "rgb24") for fr in c.decode(video = 0)]
    return [got[int((j + 0.5) * len(got) / n)] for j in range(n)] if n else got


def measure(f):
    h = hashlib.sha256(); got = frames(f)
    for z in got: h.update(z.tobytes())
    return {"px": h.hexdigest()[:16], "frames": len(got), "shape": list(got[0].shape)}


def clip(c, x, spec):
    i, g, w, h = spec; t = time.time(); k = {"p": i, "guidance": g, "size": [w, h], "marks": []}; x["clips"].append(k); last = None
    c.video_generate(P[i][0], negative_prompt = P[i][1], guidance = g, steps = 8, width = w, height = h, num_frames = 121, seed = 1234 + i)
    while True:
        q = c.video_generate_progress(timeout = 300); now = time.time() - t; m = (q.get("phase"), q.get("step"), q.get("total_steps"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.25)
    k["s"] = round(time.time() - t, 2)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    f = out.with_name(f"{x['arm']}_{len(x['clips']) - 1:02d}_p{i}_g{g:g}_{w}.mp4"); f.write_bytes(c.video_file(q["video"]["id"])); k["file"] = f.name; k["recorded"] = {z: q["video"].get(z) for z in ("guidance", "negative_prompt", "steps")}; k.update(measure(f)); print(x["arm"], json.dumps({z: k[z] for z in k if z != "marks"}), flush = True); save()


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
        x["renders"] = [json.loads(l.split("R28X ", 1)[1]) for l in L if "R28X {" in l]; x["events"] = [l[:300] for l in L if KEEP.search(l) and "R28X {" not in l][:60]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


def score():
    """Cosine of 8 frames per clip to the unwanted thing and to the wanted prompt (CPU)."""
    os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1"); import torch
    from huggingface_hub import snapshot_download
    from transformers import CLIPModel, CLIPProcessor
    d = snapshot_download("openai/clip-vit-large-patch14", allow_patterns = ["*.json", "*.txt", "model.safetensors"]); m, pr = CLIPModel.from_pretrained(d).eval(), CLIPProcessor.from_pretrained(d); un = lambda z: torch.nn.functional.normalize(getattr(z, "pooler_output", z), dim = -1)
    with torch.inference_mode():
        T = un(m.get_text_features(**pr.tokenizer(["a photo of " + q[2] for q in P] + [q[0] for q in P], return_tensors = "pt", padding = True, truncation = True)))
        for x in r["runs"]:
            for k in x["clips"]:
                if "file" not in k: continue
                s = un(m.get_image_features(**pr.image_processor(frames(out.with_name(k["file"]), 8), return_tensors = "pt"))) @ T.T
                k["clip"] = {"unwanted": round(float(s[:, k["p"]].mean()), 5), "wanted": round(float(s[:, 8 + k["p"]].mean()), 5), "unwanted_frames": [round(float(v), 4) for v in s[:, k["p"]]]}
                save()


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
        r["trees"] = {k: "stage2_guidance_enabled" in (z / "core/inference/video_ltx25.py").read_text(encoding = "utf-8") for k, z in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        for part in a.order.split(","):
            if part[0] in r.get("dead", []): r["runs"].append({"arm": part, "clips": [], "error": "its files did not load"}); continue
            serve(part, base if part[1] == "B" else head)
            if part.endswith("0") and r["runs"][-1].get("error"): r.setdefault("dead", []).append(part[0])
        try: score()
        except Exception as e: r["score_error"] = repr(e)[:600]; print("score", r["score_error"], flush = True)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
