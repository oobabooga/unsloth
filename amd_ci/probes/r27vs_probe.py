#!/usr/bin/env python3
"""One short MiniMax-H3 clip per fresh Studio server under Windows (864x480, 124 frames, 2 steps): host memory after the load and the time of the video decode, for three ways to hold the decoder weights."""
import argparse, json, os, re, secrets, socket, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r27vs"; sys.path.insert(0, str(HERE)); E = os.environ; T0 = time.time()
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--minutes", type = float, default = 80); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); R = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
import psutil, hubpin
from studio_client import StudioClient
tmp = Path(E.get("RUNNER_TEMP") or E["TMPDIR"]) / "r27vs"; DRY = E.get("R27V_DRY"); pw = "r27v-" + secrets.token_hex(8); tree = Path(a.checkout).resolve() / "studio/backend"; G = 2.0**30; PIN = hubpin.start()
# the switch off = the decode Windows has today; "pad" = the patch with nothing set
ARMS = {"main": {"UNSLOTH_H3_VAE_ROCM_PITCH": "0"}, "pad": {}, "pad pinned": {"UNSLOTH_R27V_PLACE": "pinned"}}
ASK = {"train": "A steam train crosses a stone bridge over a green valley, white smoke drifting, late afternoon light; the engine chugs and a whistle blows.", "waves": "Waves roll onto a black sand beach under a cloudy sky, foam sliding back; the deep sound of surf and distant gulls."}
LOW = {"on": False, "phase": "", "got": {}}
def watch():
    while True:
        if LOW["on"]: v = psutil.virtual_memory().available / G; LOW["got"][LOW["phase"]] = min(v, LOW["got"].get(LOW["phase"], 1e9))
        time.sleep(0.1)
threading.Thread(target = watch, daemon = True).start()
def host(srv):
    P = [srv, *srv.children(recursive = True)]; r = {"private": 0.0, "rss": 0.0, "processes": len(P)}
    for q in P:
        try: m = q.memory_info(); r["private"] += getattr(m, "private", m.rss) / G; r["rss"] += m.rss / G
        except psutil.Error: pass
    v = psutil.virtual_memory(); r.update({"machine available": v.available / G, "machine used": v.used / G}); return {k: round(x, 2) for k, x in r.items()}
def kill(srv):
    try: P = [*srv.children(recursive = True), srv]
    except psutil.Error: return
    for f in ("terminate", "kill"):
        for q in P:
            try: getattr(q, f)()
            except psutil.Error: pass
        _, P = psutil.wait_procs(P, timeout = 30)
        if not P: return
def one(n, i, clips):
    r = {"arm": n}; R["runs"].append(r); home = tmp / f"home_{i}"; home.mkdir(parents = True, exist_ok = True); lp = tmp / f"server_{i}.log"
    env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") and not k.startswith("UNSLOTH_")}
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_XET = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(tmp / "hf"), HF_ENDPOINT = PIN if i == 0 else hubpin.HUB, UNSLOTH_STUDIO_PASSWORD = pw)
    env["PYTHONPATH"] = os.pathsep.join([str(tree), *filter(None, [E.get("R27V_PYDEPS")])]); env.update(q.split("=", 1) for q in E.get("R27V_SERVER_ENV", "").split(",") if q); env.update(ARMS[n])
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    LOW.update(on = True, phase = "load", got = {}); r["machine before"] = round(psutil.virtual_memory().available / G, 2)
    with open(lp, "w", encoding = "utf-8") as f: srv = psutil.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = env, stdout = f, stderr = subprocess.STDOUT)
    def lines(): return lp.read_text(encoding = "utf-8", errors = "replace").splitlines()
    def events():
        for l in lines():
            try: d = json.loads(l); yield datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")).timestamp(), d
            except Exception: pass  # noqa: BLE001 - not an event line
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(300):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)  # noqa: BLE001
        c.login(); r["idle"] = host(srv); t = time.time(); m = json.loads(DRY) if DRY else dict(model_path = "MiniMaxAI/MiniMax-H3"); st = c.video_load(**m, memory_mode = "auto", timeout = 3600 if i == 0 else 900, poll = 1.0) or {}
        r["load_s"] = round(time.time() - t, 1); time.sleep(5); r["loaded"] = host(srv); r["status"] = {k: st.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_optims")}; save()
        W, H, N = json.loads(E["R27V_DRY_SIZE"]) if DRY else (864, 480, 124); r["clips"] = {}
        for q, name in enumerate(clips):
            LOW["phase"] = name; t = time.time(); y = r["clips"][name] = {}
            c.video_generate(ASK[name], width = W, height = H, num_frames = N, steps = 2, seed = 1001 + q); g = c.video_wait(timeout = 1200, poll = 0.3, progress_timeout = 120); y["s"] = round(time.time() - t, 1)
            x = [(w, d) for w, d in events() if w >= t]; dec = next((w for w, d in x if d.get("phase") == "decode"), None); snk = next((w for w, d in x if "h3_u8_sink" in d.get("event", "")), None); fin = next((w for w, d in x if d.get("phase") == "completed"), None)
            y.update(decode_video_s = round(snk - dec, 2) if snk and dec else None, decode_to_done_s = round(fin - dec, 2) if fin and dec else None); (out.parent / f"clip_{i}_{n.replace(' ', '_')}_{name}.mp4").write_bytes(c.video_file(g["video"]["id"])); y["host"] = host(srv); save()
        LOW["phase"] = "rest"; time.sleep(3 if DRY else 60 if clips else 1); r["after rest"] = host(srv); r["done"] = True
    except Exception as x: r["error"] = str(getattr(x, "detail", x))[:1200]  # noqa: BLE001
    finally:
        LOW["on"] = False; r["lowest available"] = {k: round(v, 2) for k, v in LOW["got"].items()}; r["lowest"] = min(r["lowest available"].values(), default = None); r["lost at most"] = round(r["machine before"] - (r["lowest"] or 0), 2); kill(srv); L = [l for l in lines() if pw not in l and "assword" not in l]; r["events"] = [l[:500] for l in L if re.search(r"h3_|video\.loaded|int8_attention|rror|OutOfMem|weight_pitch", l)][:60]
        if r.get("error"): r["tail"] = [l[:400] for l in L[-40:]]; print(*r["tail"], sep = "\n")
        save(); print("RUN", json.dumps({k: v for k, v in r.items() if k not in ("events", "tail", "status")}), flush = True)
    return r.get("done")
last = 0.0
for i, (n, clips) in enumerate((("main", ()), ("main", ASK), ("pad", ASK), ("pad pinned", ASK), ("pad pinned", ASK), ("pad", ASK), ("main", ASK))):   # run 0 only downloads
    if i > 1 and (time.time() - T0) + 1.15 * last > a.minutes * 60: R.setdefault("no time", []).append(n); continue
    t = time.time(); ok = one(n, i, clips); last = time.time() - t; time.sleep(5)
    if i == 0 and not ok: break
R["s"] = round(time.time() - T0); R["done"] = set(ARMS) == {r["arm"] for r in R["runs"] if r.get("done") and r.get("clips")}; save(); sys.stdout.flush(); os._exit(0)
