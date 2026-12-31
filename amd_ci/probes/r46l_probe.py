#!/usr/bin/env python3
"""Z-Image-Turbo on Automatic runs from the ready-made INT8 file. Then Speed "Eager", sent as the page's Reapply sends it (only files that are here): is the load asked about, or is the working model gone? The real server on this chip; both states use the same files."""
import argparse, contextlib, hashlib, io, json, os, secrets, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r46l"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "loads": {}, "pictures": {}}; T0 = time.time(); M = "unsloth/Z-Image-Turbo"
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
save(); tmp = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r46l"; HUB = tmp / "hf/hub"; HUB.mkdir(parents = True, exist_ok = True); home = tmp / f"home_{a.state}"; pw = "r46l-" + secrets.token_hex(8)
if os.environ.get("HF_ENDPOINT"): os.environ["HUBPIN_MIRROR"] = os.environ["HF_ENDPOINT"]
import hubpin
from studio_client import StudioClient
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_ENDPOINT = hubpin.start(), HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(HUB), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw, NO_PROXY = "127.0.0.1,localhost")
def files(): return sorted(f"{x.name} {x.stat().st_size >> 20}" for x in HUB.glob("models--*/snapshots/*/transformer/*.safetensors")), sorted(x.name for x in HUB.glob("models--*FP8/snapshots/*/*.safetensors"))
def wait(c, t = 3000):
    end = time.time() + t
    while time.time() < end:
        q = c.images_load_progress()
        if q.get("phase") == "error": return "error: " + str(q.get("error"))[:500]
        if q.get("phase") in (None, "ready"): return "ready" if c.images_status().get("loaded") else "nothing loaded"
        time.sleep(1)
    return "timeout"
def load(c, name, **b):
    t = time.time()
    try: c.post("/api/inference/images/load", {"model_path": M, "model_kind": "pipeline", **b}); r = "HTTP 200"
    except Exception as e: r = f"HTTP {getattr(e, 'status', '?')} {str(getattr(e, 'body', e))[:500]}"
    first = round(time.time() - t, 2); w = wait(c); s = c.images_status(); q = (s.get("resolved") or {}).get("transformer_quant") or {}; full, hosted = files()
    R["loads"][name] = dict(answer = r, answer_s = first, then = w, loaded = bool(s.get("loaded")), speed = s.get("speed_mode"), quant = s.get("transformer_quant"), artifact = q.get("artifact"), full = full, hosted = hosted, s = round(time.time() - t, 1)); print(name, json.dumps(R["loads"][name]), flush = True); save()
def draw(c, name):
    t = time.time(); x = R["pictures"][name] = {}
    try:
        j = c.images_generate("a small red boat on a lake at dawn, photograph", timeout = 1500, seed = 7, width = 768, height = 768, steps = 8); d = c.images_file(j["images"][0]["id"]); out.with_name(f"r46l_{a.state}_{name}.png").write_bytes(d)
        from PIL import Image
        x["sha"] = hashlib.sha256(Image.open(io.BytesIO(d)).convert("RGB").tobytes()).hexdigest()[:16]
    except Exception as e: x["error"] = f"HTTP {getattr(e, 'status', '?')} {str(getattr(e, 'body', e))[:300]}"
    x["s"] = round(time.time() - t, 1); print("picture", name, json.dumps(x), flush = True); save()
lp = tmp / f"{a.state}.log"; srv = None
try:
    be = Path(a.checkout).resolve() / "studio" / "backend"
    with socket.socket() as q: q.bind(("127.0.0.1", 0)); port = q.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R46L_DEPS")])])), stdout = open(lp, "w"), stderr = subprocess.STDOUT, start_new_session = True); c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 1800)
    for _ in range(600):
        if srv.poll() is not None: raise RuntimeError(f"server ended {srv.returncode}")
        try: c.health(); break
        except Exception: time.sleep(1)
    c.login(); load(c, "automatic"); draw(c, "automatic")
    for speed in ("off", "eager"):
        if not c.images_status().get("loaded"): break
        plan = c.images_download_plan(M, model_kind = "pipeline", speed_mode = speed); R[f"plan_{speed}_gb"] = round(sum(e.get("bytes") or 0 for e in plan.get("entries") or []) / 1e9, 1)
        load(c, speed, speed_mode = speed, local_files_only = True); draw(c, f"after_{speed}")
except Exception as e: R["error"] = repr(e)[:900]; print("ERROR", R["error"], flush = True)
finally:
    if srv is not None:
        for s in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(Exception): os.killpg(srv.pid, s); srv.wait(60); break
    L = [l[:400] for l in (lp.read_text(errors = "replace").splitlines() if lp.exists() else []) if pw not in l and "assword" not in l]; R["log"] = [l for l in L if "files_not_here" in l or "load_failed" in l or "denoiser_prequant" in l or "rocm" in l.lower()][-60:]; R["tail"] = L[-60:]
R["min"] = round((time.time() - T0) / 60, 1); save(); print("done", R["min"], "min", flush = True); os._exit(0)
