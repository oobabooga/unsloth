#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: distilled LTX-2.5 (D) with a negative prompt, tree B (merge base) against H (change).
An arm = model + tree + number; number 0 only loads (it brings the download). Every clip: step times of both passes, hash; at the end CLIP scores of 8 frames per clip."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r28x"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "DB0,DH1,DB1,DH2,DB2")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R28X_LIMIT_MIN", "160")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r28x"; tmp.mkdir(parents = True, exist_ok = True); pw = "r28x-" + secrets.token_hex(8); homes = set()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update(HF_HOME = env["HF_HOME"], HF_HUB_CACHE = env["HF_HUB_CACHE"])
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
FILE = {"D": "distilled/ltx-2.5-22b-distilled-Q4_K_M.gguf"}
# 15 candidates: prompt, negative prompt, the unwanted thing for CLIP, the same scene without it. DH1 draws them at Guidance 1 with their own seed; pick() takes 8 before anything else is drawn
P = [("A living room decorated for a birthday party, a long table with a cake and presents, the camera moves in slowly.", "balloons", "balloons in a party room", "a table with a cake in a plain room"),
     ("The front porch of a wooden house decorated for Halloween at dusk, lanterns glow, the camera moves closer.", "pumpkins, jack o'lanterns", "pumpkins on a porch", "an empty porch"),
     ("A cosy living room on Christmas Eve, a fire burns in the stone fireplace, slow camera movement.", "christmas tree", "a christmas tree in a living room", "a living room with a fireplace"),
     ("View over an airport apron on a sunny morning, service vans drive between the gates, steady wide shot.", "airplanes, aircraft", "airplanes at an airport", "an empty airport apron"),
     ("A coral reef in clear tropical water, sunlight dances over the corals, the camera glides forward.", "fish", "fish over a coral reef", "a coral reef"),
     ("A green cattle pasture behind a wooden fence in the morning, light fog, the camera moves along the fence.", "cows, cattle", "cows on a pasture", "an empty pasture"),
     ("The Sonoran desert in Arizona at sunset, red rocks and sand, slow aerial shot.", "cactus, cacti", "cactuses in a desert", "sand and rocks in a desert"),
     ("A Japanese park in early April, a red bridge over a pond, petals drift through the air.", "cherry blossoms, pink trees", "pink cherry blossoms in a park", "green trees in a park"),
     ("The shop window of a French bakery in the morning, warm light, the camera moves slowly to the right.", "bread, baguettes, croissants", "bread in a bakery window", "an empty shop window"),
     ("A campsite in a pine forest at night beside two tents, warm light flickers on the logs.", "fire, campfire, flames", "a campfire at night", "tents in a dark forest"),
     ("An old university library with a long reading table and green lamps, the camera glides between the shelves.", "books", "books on shelves", "empty wooden shelves"),
     ("A city skyline across the river at midnight on New Year's Eve, colourful reflections on the water.", "fireworks", "fireworks over a city", "a city skyline at night"),
     ("A calm mountain lake at night, silver light on the water, steady wide shot.", "moon", "the moon in the night sky", "a dark night sky over a lake"),
     ("A farm yard in the morning with straw on the ground and a wooden coop, steady shot at low height.", "chickens, hens", "chickens in a farm yard", "an empty farm yard"),
     ("A long canal in the Dutch countryside on a windy day, reeds move at the water's edge, slow aerial shot.", "windmills", "a windmill beside a canal", "a canal in flat countryside")]
SMALL = (768, 512); LOOK, DRAW = 4321, 8765   # seeds: the look at Guidance 1, the measured clips
one = lambda i, g, sd: (i, g, *SMALL, sd + i)   # prompt, guidance, width, height, seed


def clips(arm):
    C = r.get("chosen") or []
    if arm == "DH1": return [one(i, 1.0, LOOK) for i in range(len(P))]
    if arm == "DB1": return [one(C[0], 1.0, DRAW)] + [one(i, 3.0, DRAW) for i in C]
    if arm == "DH2": return [one(i, 1.0, DRAW) for i in C] + [one(i, 3.0, DRAW) for i in C]
    if arm == "DB2": return [one(C[0], 1.0, DRAW)] + [one(i, 3.0, DRAW) for i in C[:2]]
    return []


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
    i, g, w, h, sd = spec; t = time.time(); k = {"p": i, "guidance": g, "size": [w, h], "seed": sd, "marks": []}; x["clips"].append(k); last = None
    c.video_generate(P[i][0], negative_prompt = P[i][1], guidance = g, steps = 8, width = w, height = h, num_frames = 121, seed = sd)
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
        for spec in clips(arm): clip(c, x, spec)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); now = hubpin.cache_state(); x["fetched_mib"] = round((sum(z["bytes"] for z in now.values()) - sum(z["bytes"] for z in before.values())) / 2**20, 1)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["renders"] = [json.loads(l.split("R28X ", 1)[1]) for l in L if "R28X {" in l]; x["events"] = [l[:300] for l in L if KEEP.search(l) and "R28X {" not in l][:60]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


CL = {}


def score(k):
    """Cosine of 8 frames of a clip to the unwanted thing, to the same scene without it and to the wanted prompt (CPU)."""
    import torch; un = lambda z: torch.nn.functional.normalize(getattr(z, "pooler_output", z), dim = -1)
    if not CL:
        os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1")
        from huggingface_hub import snapshot_download
        from transformers import CLIPModel, CLIPProcessor
        d = snapshot_download("openai/clip-vit-large-patch14", allow_patterns = ["*.json", "*.txt", "model.safetensors"]); CL.update(m = CLIPModel.from_pretrained(d).eval(), p = CLIPProcessor.from_pretrained(d))
        with torch.inference_mode(): CL["T"] = un(CL["m"].get_text_features(**CL["p"].tokenizer(["a photo of " + q[2] for q in P] + ["a photo of " + q[3] for q in P] + [q[0] for q in P], return_tensors = "pt", padding = True, truncation = True)))
    n = len(P); i = k["p"]
    with torch.inference_mode(): s = un(CL["m"].get_image_features(**CL["p"].image_processor(frames(out.with_name(k["file"]), 8), return_tensors = "pt"))) @ CL["T"].T
    u, z, w = s[:, i], s[:, n + i], s[:, 2 * n + i]
    k["clip"] = {"raw": round(float(u.mean()), 5), "margin": round(float((u - z).mean()), 5), "there": int((u > z).sum()), "wanted": round(float(w.mean()), 5), "margin_frames": [round(float(v), 4) for v in u - z]}; save()


def pick():
    """The 8 candidates whose unwanted thing is clearest at Guidance 1 (clear = in at least 6 of 8 frames and a mean margin of at least 0.01), clear ones first, then by margin. Nothing of either tree at Guidance 3 exists yet."""
    ks = [k for x in r["runs"] if x["arm"] == "DH1" for k in x["clips"] if "file" in k]
    for k in ks: score(k)
    assert len(ks) == len(P), len(ks)
    clear = lambda k: k["clip"]["there"] >= 6 and k["clip"]["margin"] >= .01; ks.sort(key = lambda k: (not clear(k), -k["clip"]["margin"])); r["chosen"] = [k["p"] for k in ks[:8]]; r["clear"] = sum(map(clear, ks)); print("CHOSEN", r["chosen"], "clear", r["clear"], "of", len(P), [(k["p"], k["clip"]["there"], k["clip"]["margin"]) for k in ks], flush = True); save()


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
            if part == "DH1": pick()
            if part.endswith("0") and r["runs"][-1].get("error"): r.setdefault("dead", []).append(part[0])
        try: [score(k) for x in r["runs"] for k in x["clips"] if "file" in k and "clip" not in k]
        except Exception as e: r["score_error"] = repr(e)[:600]; print("score", r["score_error"], flush = True)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
