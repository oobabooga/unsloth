#!/usr/bin/env python3
"""Probe R19y clips: LTX-2.5 GGUF UD-Q4_K_XL, 1280x704, 121 frames, on the chip this runs on. The head state runs one load that only fetches files, then M P P M: M = base checkout, P = head checkout with
UNSLOTH_DIFFUSION_GGUF_W8A8=1 (this chip is not on the list). A new server each, three prompts; the first clip after a load is listed apart. The base state only names the card."""
import argparse, datetime, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r19yc"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R19Y_LIMIT_MIN", "125")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r19yc"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r19y-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PROMPTS = ["A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "A paper boat drifts down a rain-soaked city gutter at dusk, neon reflections rippling; distant traffic and rain patter.", "A glassblower turns a glowing orange vase over a furnace in a dim workshop, sparks drifting; the roar of the flame."]
KEEP = re.compile(r"gguf_w8a8|video\.loaded|parity probe|out of memory|OutOfMemory|load_failed|patch: skipping|offload|compiled dequant", re.I)


def stop(srv):
    try:
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL) if not WIN else srv.kill()
        except Exception: pass


def serve(n, arm, be, clips):
    from studio_client import StudioClient
    x = {"n": n, "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{n}_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_DIFFUSION_GGUF_W8A8": "1"} if arm == "P" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(10); t = time.time(); st = c.video_load("unsloth/LTX-2.5-GGUF", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", memory_mode = "auto", timeout = 4800, poll = 0.3); x["load_s"] = round(time.time() - t, 1)
        st = c.video_status(); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_mode", "speed_optims", "transformer_quant")}; print(n, arm, x["load_s"], x["status"], flush = True); save()
        for i in range(clips):
            if (time.time() - T0) / 60 > LIM: x["error"] = "time"; break
            t = time.time(); c.video_generate(PROMPTS[i], width = 1280, height = 704, num_frames = 121, seed = 1234 + i); seen = {}
            while True:
                q = c.video_generate_progress(timeout = 60)
                if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], time.time() - t)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 2400: raise RuntimeError("clip timeout")
                time.sleep(0.15)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            s = round(time.time() - t, 1); ks = sorted(seen); x["clips"].append({"s": s, "steps_at": [round(seen[k], 1) for k in ks]}); print(n, arm, i, x["clips"][-1], flush = True); save()
            d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"])
            out.with_name(f"clip_{n}_{arm}_p{i}.mp4").write_bytes(d)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:40]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-15:]
        save(); print(json.dumps(x)[:3000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "ROCM_ARCHS" in (d / "core/inference/diffusion_gguf_w8a8.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}
        for n, arm in enumerate(os.environ.get("R19Y_ORDER", "MMPPM")): serve(n, arm, base if arm == "M" else head, 0 if n == 0 else 3)
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
