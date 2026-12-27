#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: LTX-2.5 clips from a picture, the held frame at the clip's noise level (old) against its own (new). --plan MODEL:ARM:PROMPT:WxHxF:STEPS,... in this order, one server per arm in a row."""
import argparse, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r33c"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 165)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r33c"; tmp.mkdir(parents = True, exist_ok = True); pw = "r33c-" + secrets.token_hex(8); O = out.parent / "r33c"; O.mkdir(exist_ok = True); be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
import base64
P = {"p0": "An elderly fisherman with a grey beard and a knitted cap holds a mug of coffee in the harbour, looks into the camera and says calmly: \"The sea was kind to us this morning.\" Gulls and small waves, steady shot.",
     "p1": "The red fox turns its head, sniffs the cold air and walks slowly to the left through the snow, its breath steaming; soft crunch of snow.",
     "p2": "Rain falls in front of the small shop at night, the neon sign flickers, a person walks past the lit window; steady rain and a distant car."}
SEED = {"p0": 7100, "p1": 7101, "p2": 7102}; B64 = lambda p: "data:image/jpeg;base64," + base64.b64encode((H / f"start{p[1]}.jpg").read_bytes()).decode()
M = {"int8": ("unsloth/LTX-2.5-FP8", {}), "bf16": ("unsloth/LTX-2.5-GGUF", {"gguf_filename": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors", "model_kind": "single_file"})}


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(150); return
        except Exception: pass


def serve(n, model, arm, clips):
    from studio_client import StudioClient
    x = {"name": f"{n}_{model}_{arm}", "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{x['name']}.log"; uh = tmp / "user"; (uh / "studio").mkdir(parents = True, exist_ok = True); log = lambda: lp.read_text(encoding = "utf-8", errors = "replace").splitlines()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), **({} if n else {"UNSLOTH_STUDIO_PASSWORD": pw}), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), R33C_DIR = str(tmp), **({"UNSLOTH_LTX2_HELD_FRAME_LEVEL": "0"} if arm == "old" else {"R33C_MODE": arm} if arm in ("save", "replay") else {}))
    srv = subprocess.Popen([sys.executable, str(H / "hook.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); t = time.time(); c.video_load(M[model][0], timeout = 3600, poll = 0.5, **M[model][1]); st = c.video_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: st.get(k) for k in ("repo_id", "gguf_filename", "base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype")}; x["defaults"] = {k: (st.get("defaults") or {}).get(k) for k in ("steps", "guidance", "num_frames", "fps")}; print(x["name"], "LOAD", x["load_s"], json.dumps(x["status"]), json.dumps(x["defaults"]), flush = True); save()
        for pr, size, steps in clips:
            if (time.time() - T0) / 60 > a.lim: x["cut"] = True; print("CUT", pr, size, flush = True); break
            w, h, f = map(int, size.split("x")); k = {"prompt": pr, "size": size, "steps": steps}; x["clips"].append(k); n0 = len(log()); t = time.time(); last = 0; c.video_generate(P[pr], width = w, height = h, num_frames = f, seed = SEED[pr], first_frame = B64(pr))
            while True:
                q = c.video_generate_progress(timeout = 300); now = time.time() - t
                if q.get("step") and q["step"] >= last + 5: last = q["step"]; print("  step", last, "of", q.get("total_steps"), round(now), "s", flush = True)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if (time.time() - T0) / 60 > a.lim + 25 or srv.poll() is not None: raise RuntimeError("time limit or server gone")
                time.sleep(1)
            k["s"] = round(now, 1)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            k["marks"] = [l for l in log()[n0:] if l.startswith(("DIFF", "CALL"))]; print(*k["marks"], sep = "\n", flush = True); k["file"] = f"{model}_{pr}_{size}_{steps}_{arm}.mp4"; (O / k["file"]).write_bytes(c.video_file(q["video"]["id"])); k["recorded"] = {z: q["video"].get(z) for z in ("guidance", "steps", "width", "height", "num_frames", "fps")}; print(x["name"], json.dumps(k), flush = True); save()
    except Exception as ex:
        if arm == "replay" and any(l.startswith("REPLAY done") for l in log()): x["replay"] = [l for l in log() if l.startswith(("DIFF", "DTYPE"))]; print(*x["replay"], sep = "\n", flush = True); save(); return
        x["error"] = str(getattr(ex, "detail", ex))[:900]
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
