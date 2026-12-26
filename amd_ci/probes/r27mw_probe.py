#!/usr/bin/env python3
"""Whole MiniMax-H3 clips through a real Studio server, everything on Auto, 864x480, 124 frames: one server per tree, the same prompts and seeds."""
import argparse, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r27mw"; sys.path.insert(0, str(HERE)); E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--clips", default = "fox:20,train:8,waves:8"); p.add_argument("--plain", action = "store_true", help = "INT8 attention of the decoder off"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); R = {"state": a.state, "clips": {}}; save = lambda: out.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); save()
tmp = Path(E.get("RUNNER_TEMP") or E["TMPDIR"]) / "r27mw"; home = tmp / ("home_" + a.state + "_plain" * a.plain); home.mkdir(parents = True, exist_ok = True); pw = "r27m-" + secrets.token_hex(8); DRY = E.get("R27M_DRY")
ASK = {"fox": "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "train": "A steam train crosses a stone bridge over a green valley, white smoke drifting, late afternoon light; the engine chugs and a whistle blows.", "waves": "Waves roll onto a black sand beach under a cloudy sky, foam sliding back; the deep sound of surf and distant gulls."}
import hubpin
from studio_client import StudioClient
env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_XET = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(tmp / "hf"), HF_ENDPOINT = hubpin.start() if a.state == "base" else hubpin.HUB)
S = next((f.parent for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")), None); peak = {"now": 0, "on": True}
def used(): return sum(int((S / f"mem_info_{k}_used").read_text()) for k in ("gtt", "vram")) >> 20 if S else 0
def watch():
    while peak["on"]:
        try: peak["now"] = max(peak["now"], used())
        except OSError: pass
        time.sleep(0.05)
threading.Thread(target = watch, daemon = True).start()
tag = a.state + ("_plain" if a.plain else ""); tree = Path(a.checkout).resolve() / "studio/backend"; lp = tmp / f"server_{tag}.log"
with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
env.update({"UNSLOTH_H3_VAE_INT8_ATTENTION": "0"} if a.plain else {}); env["PYTHONPATH"] = os.pathsep.join([str(tree), *filter(None, [E.get("R27M_PYDEPS")])]); env.update(q.split("=", 1) for q in E.get("R27M_SERVER_ENV", "").split(",") if q); env["UNSLOTH_STUDIO_PASSWORD"] = pw
srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = env, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
def events():
    L = []
    for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines():
        try: d = json.loads(l); L.append((datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")).timestamp(), d))
        except Exception: pass  # noqa: BLE001 - not an event line
    return L
try:
    c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
    for _ in range(300):
        if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
        try: c.health(); break
        except Exception: time.sleep(1)  # noqa: BLE001
    c.login(); t = time.time(); m = json.loads(DRY) if DRY else dict(model_path = "MiniMaxAI/MiniMax-H3"); st = c.video_load(**m, memory_mode = "auto", timeout = 4500, poll = 1.0) or {}
    R["load_s"] = round(time.time() - t, 1); R["status"] = {k: st.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}; R["memory_after_load"] = used(); save()
    for i, q in enumerate(a.clips.split(",")):
        n, steps = q.split(":"); peak["now"] = 0; t = time.time(); v = R["clips"][n] = {"steps": int(steps)}; W, H, N = (864, 480, 124) if not DRY else json.loads(E["R27M_DRY_SIZE"])
        c.video_generate(ASK[n], width = W, height = H, num_frames = N, steps = int(steps), seed = 1000 + i); g = c.video_wait(timeout = 3000, poll = 0.2, progress_timeout = 120); v["s"] = round(time.time() - t, 1); v["peak_mib"] = peak["now"]
        x = [(w, d) for w, d in events() if w >= t]; dec = next((w for w, d in x if d.get("phase") == "decode"), None); snk = next((w for w, d in x if "h3_u8_sink" in d.get("event", "")), None); fin = next((w for w, d in x if d.get("phase") == "completed"), None)
        v.update(decode_video_s = round(snk - dec, 2) if snk and dec else None, decode_to_done_s = round(fin - dec, 2) if fin and dec else None); (out.parent / f"{n}_{tag}.mp4").write_bytes(c.video_file(g["video"]["id"])); save(); print("CLIP", tag, n, json.dumps(v), flush = True)
    R["done"] = True
except Exception as x: R["error"] = str(getattr(x, "detail", x))[:1200]  # noqa: BLE001
finally:
    peak["on"] = False
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); break
        except subprocess.TimeoutExpired: pass
        except ProcessLookupError: break
    L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if pw not in l and "assword" not in l]; R["events"] = [l[:700] for l in L if re.search(r"h3_|video\.loaded|int8_attention|rror|OutOfMem|weight_pitch|hosted", l)][:120]
    if R.get("error"): R["tail"] = [l[:400] for l in L[-40:]]; print(*R["tail"], sep = "\n")
    save()
if a.state == "head" and not a.plain:   # a third server: the patch without INT8 attention
    q = out.parent / "obs_plain.json"; subprocess.run([sys.executable, str(Path(__file__).resolve()), "--state", "head", "--plain", "--checkout", a.checkout, "--out", str(q), "--clips", a.clips], timeout = 4000); R["plain"] = json.loads(q.read_text(encoding = "utf-8")) if q.exists() else {}; save()
