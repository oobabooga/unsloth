#!/usr/bin/env python3
"""Probe R20j: Z-Image-Turbo, 1024x1024, 8 steps, 24 prompts with fixed seeds on one card, one tree: R = 16 bits, W = INT8 weights only (converted at load), H = the published INT8 file
(INT8 multiplies, this chip's Auto), Q = R again after a restart (6 prompts, the noise of the comparison). A new server each. The pictures go into the artifact; nothing is judged here."""
import argparse, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r20j"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R20J_LIMIT_MIN", "90")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r20j"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r20j-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
env.pop("HF_HUB_CACHE", None); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PROMPTS = ["A wooden shop sign that reads 'FRESH BREAD' above a small bakery door, morning light", "A potter shaping a clay bowl on a wheel, close view of both hands, workshop dust in the light",
    "A steam locomotive crossing a stone viaduct in autumn, long shadows", "A white cup of green tea on a slate table, a sprig of mint beside it, soft window light",
    "An old map maker at a desk full of rulers and compasses, candle light, portrait", "A chalkboard with the words 'OPEN AT NINE' and a drawing of a sun, cafe wall",
    "A flock of cranes over a misty lake at sunrise, wide view", "Isometric drawing of a small island farm with a windmill, clean flat colours",
    "A woman playing a cello on an empty stage, side light, both hands visible", "A glass jar full of coloured marbles on a windowsill, strong reflections",
    "A crowded harbour with fishing boats and stacked nets, overcast sky", "A blue enamel kettle on a camp stove beside a tent, pine forest, dusk",
    "A mossy stone bridge over a creek in a dense green forest", "A bookshop window at night with a neon sign that says 'BOOKS'", "A tortoise walking over dry cracked earth, low angle, sharp shell texture",
    "A bowl of ramen with a halved egg, spring onions and steam, top view", "A knight chess piece on a marble board, black background, one light", "Three children flying kites on a grassy hill, bright clouds, painted in gouache",
    "An astronaut sitting on a park bench feeding pigeons, light rain", "A train ticket from 1950 with the text 'LISBON TO PORTO', paper texture, scan", "A desert highway under a thunderstorm, one bolt of lightning, wide view",
    "A tailor measuring cloth with a yellow tape, hands and scissors on the table", "A cross section drawing of a beehive with small labels, ink on paper", "A tram climbing a steep street between tiled houses, warm evening light"]
KEEP = re.compile(r"hosted int8|native W8A8|native int8|weight-only|int8 weights|transformer_quant|parity probe|out of memory|OutOfMemory|load_failed|patch: skipping|image\.loaded|diffusion\.loaded|int8 attention", re.I)
BF16 = {"UNSLOTH_DIFFUSION_RDNA_AUTO_ZIMAGE_W8A8": "0"}
ARMS = {"R": (BF16, {}), "W": ({"UNSLOTH_NATIVE_INT8_ACT": "0"}, {"transformer_quant": "int8"}), "H": ({}, {}), "Q": (BF16, {})}


def stop(srv):
    try:
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL) if not WIN else srv.kill()
        except Exception: pass


def serve(arm, be, count):
    from studio_client import StudioClient
    x = {"arm": arm, "s": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; ae, lf = ARMS[arm]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **ae, **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(10); t = time.time(); c.images_load("Tongyi-MAI/Z-Image-Turbo", timeout = 3600, poll = 0.3, **lf); x["load_s"] = round(time.time() - t, 1)
        st = c.images_status(); x["status"] = {k: st.get(k) for k in ("transformer_quant", "dtype", "offload_policy", "speed_mode", "speed_optims")}; print(arm, x["load_s"], x["status"], flush = True); save()
        for i in range(count):
            if (time.time() - T0) / 60 > LIM: x["error"] = "time"; break
            t = time.time(); m = c.images_generate(PROMPTS[i], width = 1024, height = 1024, steps = 8, guidance = 0.0, seed = 3001 + i, batch_size = 1)["images"][0]; x["s"].append(round(time.time() - t, 2))
            out.with_name(f"r20j_{arm}_{i:02d}.png").write_bytes(c.get(m["url"], raw = True) if m.get("url") else c.images_file(m["id"]))
        print(arm, x["s"], flush = True)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:30]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-15:]
        save(); print(json.dumps(x)[:3000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        be = Path(a.checkout).resolve() / "studio" / "backend"
        for arm in os.environ.get("R20J_ARMS", "RWHQ"): serve(arm, be, 6 if arm == "Q" else len(PROMPTS))
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
