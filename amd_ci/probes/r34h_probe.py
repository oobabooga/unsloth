#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: the full LTX-2.5 with a distilled LoRA, two passes (two) against one pass with the LoRA on in every step (one, the off switch = main) and without a LoRA (plain). --plan MODEL:ARM:PROMPT:WxHxF:STEPS,... in this order, one server per arm in a row."""
import argparse, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r34h"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 165)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r34h"; tmp.mkdir(parents = True, exist_ok = True); pw = "r34h-" + secrets.token_hex(8); O = out.parent / "r34h"; O.mkdir(exist_ok = True); be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
P = {"fox": "A red fox trots through fresh snow at the edge of a pine forest, morning light, the camera follows at low height.",
     "city": "A woman in a yellow raincoat walks across a busy city crossing in the rain, umbrellas around her, neon signs reflect on the wet street.",
     "train": "An old steam train crosses a stone viaduct in a green valley, white smoke drifts behind it, steady wide shot.",
     "potter": "Close-up of a potter's hands shaping a clay bowl on a spinning wheel, warm workshop light, clay dust in the air.",
     "baker": "A middle-aged baker with a white apron stands behind a wooden counter, looks into the camera and says calmly: \"Good morning, the bread is still warm.\" Quiet shop, soft daylight, steady medium shot.",
     "jogger": "A young woman with a ponytail jogs along a park path towards the camera, which moves back at her speed. She turns her head, smiles and says out of breath: \"Two more rounds, then I am done.\" Trees pass behind her, bright morning light, medium close-up.",
     "sign": "Close-up of a bookshop door. A hand hangs a small cream-coloured card on the glass, printed in black letters: \"OPEN DAILY 9 TO 5\". Behind the glass are shelves full of books, the camera slowly moves closer.",
     "cyclist": "A racing cyclist in a red helmet rides fast along a country road, the camera drives beside him and keeps his face in the frame. A hedge, fence posts and parked cars rush past behind him, sunny day.",
     "boat": "An older fisherman stands at the bow of a small wooden boat in choppy sea, waves break against the hull and spray flies over him. He looks into the camera and says loudly: \"The wind has turned, we are going home.\" Grey sky, handheld medium shot.",
     "market": "A fishmonger with a grey moustache and a rubber apron stands behind his stall in a crowded market hall, shoppers walk past behind him. He holds up a silver fish, looks into the camera and says: \"Caught this morning, two for the price of one.\" Medium close-up, cool daylight.",
     "skater": "A figure skater in a dark blue dress spins fast on an outdoor ice rink, ice dust flies from the blades, bare trees and string lights behind her, evening light, the camera circles slowly around her.",
     "lake": "A lone wooden canoe glides over a still mountain lake at dawn, mist lies on the water, the paddle leaves small rings, pine woods and a pale sky are mirrored in the surface, slow wide shot.",
     "traveller": "A young man with short black hair sits at the window of a moving train and looks out, his face close and in soft light, fields, trees and poles rush past outside, his reflection shows in the glass.",
     "surfer": "A surfer rides along the face of a tall green wave, the crest breaks behind him, spray flies in the wind, bright midday sun, the camera follows from the water.",
     "teacher": "A teacher with round glasses stands beside a green chalkboard on which is written in white chalk: \"7 x 8 = 56\". She points at it, turns to the camera and says: \"Seven times eight is fifty six.\" Bright classroom, medium shot."}
SEED = {"fox": 5150, "city": 5151, "potter": 5152, "train": 5154, "baker": 5156, "jogger": 7301, "sign": 7302, "cyclist": 7303, "boat": 7304, "market": 7501, "skater": 7502, "lake": 7503, "traveller": 7504, "surfer": 7505, "teacher": 7506}; M = {"ltx23": ("unsloth/LTX-2.3-GGUF", "ltx-2.3-22b-dev-Q4_K_M.gguf"), "ltx25": ("unsloth/LTX-2.5-GGUF", "ltx-2.5-22b-dev-Q4_K_M.gguf")}

LORA = "ibyteohdear/ltx-2.5-distilled-lora-450-reduced-ceil256:ltx-2.5-22b-distilled-lora-450-bf16_fro90_ceil256.safetensors"


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(150); return
        except Exception: pass


def serve(n, model, arm, clips):
    from studio_client import StudioClient
    x = {"name": f"{n}_{model}_{arm}", "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{x['name']}.log"; uh = tmp / "user"; (uh / "studio").mkdir(parents = True, exist_ok = True); log = lambda: lp.read_text(encoding = "utf-8", errors = "replace").splitlines()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), **({} if n else {"UNSLOTH_STUDIO_PASSWORD": pw}), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), **({"UNSLOTH_LTX25_DEV_TWO_STAGE": "0"} if arm == "one" else {}))
    srv = subprocess.Popen([sys.executable, str(H / "hook.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.video_load(M[model][0], gguf_filename = M[model][1], timeout = 3600, poll = 0.5, **({} if arm == "plain" else {"loras": [(LORA, 1.0)]})); st = c.video_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: st.get(k) for k in ("repo_id", "gguf_filename", "base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "loras", "baked_loras")}; x["defaults"] = {k: (st.get("defaults") or {}).get(k) for k in ("steps", "guidance", "num_frames", "fps")}; print(x["name"], "LOAD", x["load_s"], json.dumps(x["status"]), json.dumps(x["defaults"]), flush = True); save()
        for pr, size, steps in clips:
            if (time.time() - T0) / 60 > a.lim: x["cut"] = True; print("CUT", pr, size, flush = True); break
            w, h, f = map(int, size.split("x")); k = {"prompt": pr, "size": size, "steps": steps}; x["clips"].append(k); n0 = len(log()); t = time.time(); last = 0; c.video_generate(P[pr], width = w, height = h, num_frames = f, seed = SEED[pr], steps = steps)
            while True:
                q = c.video_generate_progress(timeout = 300); now = time.time() - t
                if q.get("step") and q["step"] >= last + 5: last = q["step"]; print("  step", last, "of", q.get("total_steps"), round(now), "s", flush = True)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if (time.time() - T0) / 60 > a.lim + 25 or srv.poll() is not None: raise RuntimeError("time limit or server gone")
                time.sleep(1)
            k["s"] = round(now, 1)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            k["levels"] = [l for l in log()[n0:] if l.startswith(("LEVELS", "PASS"))]; k["fwd"] = [l for l in log()[n0:] if l.startswith("FWD")]; k["passes"] = [[int(z.split()[1]), int(z.split()[2])] for z in k["levels"] if z.startswith("PASS ")]; k["file"] = f"{model}_{pr}_{size}_{steps}_{arm}.mp4"; (O / k["file"]).write_bytes(c.video_file(q["video"]["id"])); k["recorded"] = {z: q["video"].get(z) for z in ("guidance", "steps", "width", "height", "num_frames", "fps")}; print(x["name"], json.dumps({**k, "fwd": [len(k["fwd"]), *k["fwd"][:1], *k["fwd"][-3:]]}), flush = True); save()
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in log() if "assword" not in l and pw not in l]; (O / f"server_{x['name']}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", x["name"], x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True); G = []
    for q in a.plan.split(","):
        m, arm, pr, size, st = q.split(":")
        if not G or G[-1][:2] != [m, arm]: G.append([m, arm, []])
        G[-1][2].append((pr, size, int(st)))
    for n, (m, arm, cl) in enumerate(G): serve(n, m, arm, cl)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
