#!/usr/bin/env python3
"""Short MiniMax-H3 clips in fresh Studio servers (864x480, 124 frames, 2 steps), raw frames kept before the video encoder.
Windows (head state only): today's decode (switch off) against the patch: load, lowest available RAM, decode, LPIPS of 4 clips.
Linux (both states): the tree without the change twice, then the tree with it: LPIPS of 3 clips and equal latents."""
import argparse, json, os, re, secrets, shutil, socket, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r27vf"; sys.path.insert(0, str(HERE)); E = os.environ; T0 = time.time()
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--minutes", type = float, default = 80); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); WIN = sys.platform == "win32" or E.get("R27V_AS") == "win"; R = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); save()
if WIN and a.state != "head": sys.exit(0)
import psutil, hubpin
from studio_client import StudioClient
tmp = Path(E.get("RUNNER_TEMP") or E["TMPDIR"]) / "r27vf"; DRY = E.get("R27V_DRY"); pw = "r27v-" + secrets.token_hex(8); tree = Path(a.checkout).resolve() / "studio/backend"; G = 2.0**30; PIN = hubpin.start()
# the switch off = the decode Windows has today; "change" = the patch with nothing set
ARMS = {"main": {"UNSLOTH_H3_VAE_ROCM_PITCH": "0"} if WIN else {}, "change": {}}
ASK = {"train": "A steam train crosses a stone bridge over a green valley, white smoke drifting, late afternoon light; the engine chugs and a whistle blows.", "waves": "Waves roll onto a black sand beach under a cloudy sky, foam sliding back; the deep sound of surf and distant gulls.", "fox": "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "city": "Rain falls on a neon-lit city street at night, umbrellas pass, reflections ripple in the puddles; the patter of rain and distant traffic."}
SEED = {"train": 1001, "waves": 1002, "fox": 1003, "city": 1004}; Q = tmp / "clips"; Q.mkdir(parents = True, exist_ok = True); DUMP = tmp / "dump"; DUMP.mkdir(exist_ok = True)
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
# two lines for the measurement in this checkout, taken out again at the end: the frames as they leave the decoder, and a hash of every latent chunk
EDIT = {"video_stream_encode.py": ("""                len(self._sunk),
            )
""", """        import json as _j, os as _o
        _d = _o.environ["R27V_DUMP"]
        self._sunk.contiguous().numpy().tofile(_d + "/clip.raw")
        open(_d + "/clip.json", "w").write(_j.dumps(list(self._sunk.shape)))
"""), "video_minimax_h3_vae.py": ("""def _batched_decode_clip(self: Any, z: Any) -> Any:
    \"\"\"``_decode_clip`` with several tiles per decoder call (``_split_tiles`` makes them equal-sized).\"\"\"
    import torch
""", """    import hashlib as _h, os as _o
    open(_o.environ["R27V_DUMP"] + "/latents.txt", "a").write(_h.sha256(z.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16] + "\\n")
""")}
KEPT = {}
def edit():
    for f, (at, add) in EDIT.items():
        p = tree / "core/inference" / f; b = p.read_bytes(); KEPT[p] = b; crlf = b"\r\n" in b; t = b.decode("utf-8").replace("\r\n", "\n"); assert t.count(at) == 1, (f, t.count(at)); t = t.replace(at, at + add); compile(t, str(p), "exec"); p.write_bytes((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
def restore():
    for p, b in KEPT.items(): p.write_bytes(b)
def clip(c, r, n, i, name, srv, events):
    for f in DUMP.iterdir(): f.unlink()
    W, H, N = json.loads(E["R27V_DRY_SIZE"]) if DRY else (864, 480, 124); LOW["phase"] = name; t = time.time(); y = r["clips"][name] = {}
    c.video_generate(ASK[name], width = W, height = H, num_frames = N, steps = 2, seed = SEED[name]); g = c.video_wait(timeout = 1200, poll = 0.3, progress_timeout = 120); y["s"] = round(time.time() - t, 1)
    x = [(w, d) for w, d in events() if w >= t]; dec = next((w for w, d in x if d.get("phase") == "decode"), None); snk = next((w for w, d in x if "h3_u8_sink" in d.get("event", "")), None); fin = next((w for w, d in x if d.get("phase") == "completed"), None)
    y.update(decode_video_s = round(snk - dec, 2) if snk and dec else None, decode_to_done_s = round(fin - dec, 2) if fin and dec else None); k = f"{a.state}{i}_{n}_{name}"; b = c.video_file(g["video"]["id"]); (Q / f"{k}.mp4").write_bytes(b); (out.parent / f"{k}.mp4").write_bytes(b); y["host"] = host(srv)
    if DRY:
        import av, numpy as np
        with av.open(str(Q / f"{k}.mp4")) as v: f = np.stack([z.to_ndarray(format = "rgb24") for z in v.decode(video = 0)])
        f.tofile(DUMP / "clip.raw"); (DUMP / "clip.json").write_text(json.dumps(f.shape)); (DUMP / "latents.txt").write_text("dry\n")
    shutil.move(str(DUMP / "clip.raw"), str(Q / f"{k}.raw")); y["latents"] = (DUMP / "latents.txt").read_text().split(); (Q / f"{k}.json").write_text(json.dumps({"shape": json.loads((DUMP / "clip.json").read_text()), "latents": y["latents"]})); y["file"] = k; save()
def one(n, i, clips, more = ()):
    r = {"arm": n}; R["runs"].append(r); home = tmp / f"home_{a.state}{i}"; home.mkdir(parents = True, exist_ok = True); lp = tmp / f"server_{a.state}{i}.log"
    env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") and not k.startswith("UNSLOTH_")}
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_XET = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(tmp / "hf"), HF_ENDPOINT = PIN if FETCH and i == 0 else hubpin.HUB, UNSLOTH_STUDIO_PASSWORD = pw)
    env["PYTHONPATH"] = os.pathsep.join([str(tree), *filter(None, [E.get("R27V_PYDEPS")])]); env.update(q.split("=", 1) for q in E.get("R27V_SERVER_ENV", "").split(",") if q); env.update(ARMS[n], R27V_DUMP = str(DUMP))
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
        c.login(); r["idle"] = host(srv); t = time.time(); m = json.loads(DRY) if DRY else dict(model_path = "MiniMaxAI/MiniMax-H3"); st = c.video_load(**m, memory_mode = "auto", timeout = 3600 if FETCH and i == 0 else 900, poll = 1.0) or {}
        r["load_s"] = round(time.time() - t, 1); time.sleep(5); r["loaded"] = host(srv); r["status"] = {k: st.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_optims")}; save()
        r["clips"] = {}
        for name in clips: clip(c, r, n, i, name, srv, events)
        LOW["phase"] = "rest"; time.sleep(3 if DRY else 60 if clips and WIN else 1); r["after rest"] = host(srv); LOW["on"] = False
        for name in more: clip(c, r, n, i, name, srv, events)
        r["done"] = True
    except Exception as x: r["error"] = str(getattr(x, "detail", x))[:1200]  # noqa: BLE001
    finally:
        LOW["on"] = False; r["lowest available"] = {k: round(v, 2) for k, v in LOW["got"].items()}; r["lowest"] = min(r["lowest available"].values(), default = None); r["lost at most"] = round(r["machine before"] - (r["lowest"] or 0), 2); kill(srv); L = [l for l in lines() if pw not in l and "assword" not in l]; r["events"] = [l[:500] for l in L if re.search(r"h3_|video\.loaded|int8_attention|rror|OutOfMem|weight_pitch", l)][:60]
        if r.get("error"): r["tail"] = [l[:400] for l in L[-40:]]; print(*r["tail"], sep = "\n")
        save(); print("RUN", json.dumps({k: v for k, v in r.items() if k not in ("events", "tail", "status")}), flush = True)
    return r.get("done")
def score(pairs):
    (Q / "pairs.json").write_text(json.dumps(pairs)); j = out.parent / "score.json"; subprocess.run([sys.executable, "-u", str(HERE / "score.py"), str(Q), str(j), LPD], timeout = 1500, env = {k: v for k, v in E.items() if "TOKEN" not in k})
    R["score"] = json.loads(j.read_text(encoding = "utf-8")) if j.exists() else {}; save()
LPD = str(tmp / "lp"); FETCH = WIN or a.state == "base"
if not Path(LPD).exists(): q = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", LPD, "lpips", "scipy", "tqdm"], capture_output = True, text = True); print("lpips", q.returncode, q.stderr[-300:], flush = True)
if subprocess.run([sys.executable, "-c", f"import sys; sys.path.append({LPD!r}); import lpips, av, numpy; lpips.LPIPS(net = 'alex', verbose = False)"]).returncode: R["error"] = "no lpips"; save(); sys.exit(1)
ASK3 = ("fox", "train", "waves"); PLAN = [("main", (), ()), ("main", ("train", "waves"), ("fox", "city")), ("change", ("train", "waves"), ("fox", "city")), ("change", ("train", "waves"), ()), ("main", ("train", "waves"), ())] if WIN else [("main", ASK3, ()), ("main", ASK3, ())] if a.state == "base" else [("change", ASK3, ())]
last = 0.0; edit()
try:
    for i, (n, clips, more) in enumerate(PLAN):   # Windows: run 0 only downloads
        if i > 1 and (time.time() - T0) + 1.1 * last > a.minutes * 60: R.setdefault("no time", []).append(n); continue
        t = time.time(); ok = one(n, i, clips, more); last = time.time() - t; time.sleep(5)
        if not ok and i == 0: break
finally: restore()
ok = lambda k: (Q / f"{k}.raw").exists()
if WIN: P = [[f"main against change, {c}", f"head1_main_{c}", f"head2_change_{c}"] for c in ("train", "waves", "fox", "city")] + [[f"main against main, {c}", f"head1_main_{c}", f"head4_main_{c}"] for c in ("train", "waves")] + [[f"change against change, {c}", f"head2_change_{c}", f"head3_change_{c}"] for c in ("train", "waves")]
elif a.state == "head": P = [[f"main against change, {c}", f"base0_main_{c}", f"head0_change_{c}"] for c in ASK3] + [[f"main against main, {c}", f"base0_main_{c}", f"base1_main_{c}"] for c in ASK3]
else: P = []
if P: score([p for p in P if ok(p[1]) and ok(p[2])]); R["pairs missing"] = [p[0] for p in P if "raw" not in R["score"].get(p[0], {})]
R["s"] = round(time.time() - T0); R["done"] = all(r.get("done") for r in R["runs"]) and len(R["runs"]) == len(PLAN) and not R.get("pairs missing"); save(); sys.stdout.flush(); os._exit(0)
