#!/usr/bin/env python3
"""Batches of four pictures in an install without PyTorch, on the real server and engine: when does each picture arrive, how long does the batch take, what is left after Stop. An arm is M (main) or P (the change), the card (S this chip as it is, C a 24 GB card with the text encoder on the processor, T the same with the encoder on the card, O a 10 GB card that gets the offload) and the model (W klein, Q Qwen-Image-2.1), for example PTW."""
import argparse, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
import psutil
H = Path(__file__).resolve().parent / "r44y"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "MTW,PTW"); p.add_argument("--batches", type = int, default = 1); p.add_argument("--limit", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; mins = lambda: (time.time() - T0) / 60
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r44y"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r44y-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
CARD = {"S": "", "L": "", "R": "", "C": "24000", "T": "24000,te", "O": "10000"}
MODELS = {"W": (dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"), 4), "Q": (dict(model_path = "unsloth/Qwen-Image-2.1-GGUF", gguf_filename = "qwen-image-2.1-Q4_K_M.gguf"), 10)}
ASK = ["A small brown teddy bear with a red scarf on a wooden table, studio photo.", "A cozy living room with a green sofa and a tall window, evening light, photo.", "A red vintage bicycle leaning on a brick wall, morning sun, photo.", "A lighthouse on a rocky coast at dusk, waves, wide photo.", "A bowl of oranges on a blue tablecloth, window light, photo.", "A narrow street in an old town after rain, lanterns, photo."]
KEEP = re.compile(r"sd_cpp\.|r44y card|conditioning cache hit|get_learned|sampling completed|decode_first|generate_image completed|Traceback|out of memory", re.I)


class Gallery(threading.Thread):
    """Notes when each new picture is in the gallery."""
    def __init__(self, c): super().__init__(daemon = True); self.c, self.on = c, True; self.old = {i["id"] for i in self.items()}; self.t0 = time.time(); self.seen = {}; self.start()
    def items(self): g = self.c.images_gallery(limit = 60); return g.get("images") or g.get("items") or []
    def look(self):
        for i in self.items():
            if i["id"] not in self.old and i["id"] not in self.seen: self.seen[i["id"]] = (round(time.time() - self.t0, 2), i)
    def run(self):
        while self.on:
            try: self.look()
            except Exception as e: self.error = repr(e)[:200]
            time.sleep(0.3)
    def end(self):
        self.on = False; self.join(); time.sleep(1); self.look(); v = sorted(self.seen.values(), key = lambda x: x[1].get("seed") or 0)
        return [{"at": t, "seed": i.get("seed"), "offload": i.get("cpu_offload"), "id": i["id"]} for t, i in v]


def pixels(c, rows, name = None):
    from PIL import Image
    for x in rows:
        d = c.images_file(x.pop("id")); x["px"] = hashlib.sha256(Image.open(io.BytesIO(d)).convert("RGB").tobytes()).hexdigest()[:16]
        if name: out.with_name(f"{name}_{x['seed']}.png").write_bytes(d)
    return rows


def batch(c, steps, prompt, seed, n = 4, name = None):
    g = Gallery(c); t = time.time(); c.images_generate(prompt, timeout = 3000, width = 1024, height = 1024, steps = steps, seed = seed, batch_size = n); s = round(time.time() - t, 2)
    return {"total_s": s, "pictures": pixels(c, g.end(), name)}


def singles(c, steps, prompt, seed):
    t = time.time(); each = []
    for k in range(4): t1 = time.time(); c.images_generate(prompt, timeout = 3000, width = 1024, height = 1024, steps = steps, seed = seed + k); each.append(round(time.time() - t1, 2))
    return {"total_s": round(time.time() - t, 2), "each": each}


def stopped(c, steps, prompt, seed):
    g = Gallery(c); v = {}; done = threading.Event()
    def ask():
        try: c.images_generate(prompt, timeout = 3000, width = 1024, height = 1024, steps = steps, seed = seed, batch_size = 4); v["answer"] = "finished"
        except Exception as e: v["answer"] = str(e)[:200]
        done.set()
    threading.Thread(target = ask, daemon = True).start(); t = time.time()
    while not done.is_set() and time.time() - t < 1200:
        q = c.images_generate_progress()
        if (q.get("step") or 0) > 3 * steps: v["stop_at"] = [round(time.time() - t, 1), q.get("step"), q.get("total_steps")]; v["cancel"] = c.images_cancel(); break
        time.sleep(0.2)
    done.wait(300); time.sleep(3); v["pictures"] = pixels(c, g.end()); return v


def body(c, x, srv):
    m, steps = MODELS[x["arm"][2]]
    def step(name, call):
        if mins() > a.limit: x["steps"][name] = {"skipped": "time limit"}; return
        t = time.time()
        try: v = call() or {}
        except Exception as e: v = {"error": str(getattr(e, "detail", e))[:900]}
        v["s"] = round(time.time() - t, 1); x["steps"][name] = v; print(x["arm"], name, json.dumps(v)[:900], flush = True); save(); return v
    def load():
        c.images_load(**m, timeout = 5400, poll = 0.5); s = c.images_status(); return {k: s.get(k) for k in ("loaded", "engine", "device", "gguf_filename", "offload_policy", "cpu_offload", "speed_mode")}
    if step("load", load).get("error"): return
    step("warm", lambda: batch(c, steps, ASK[0], 7, 1))
    x["argv"] = [" ".join(Path(z).name if "/" in z else z for z in k.cmdline())[:900] for k in psutil.Process(srv.pid).children(recursive = True) if k.name().startswith("sd-")]
    for n in range(a.batches): step(f"batch{n + 1}", lambda: batch(c, steps, ASK[1 + n], 100 + 10 * n, name = f"{x['arm']}_{x['n']}_b{n + 1}" if n == 0 else None))
    if x["arm"][1] == "O":
        for n in range(a.batches): step(f"singles{n + 1}", lambda: singles(c, steps, ASK[3 + n % 2] + " " * n, 100 + 10 * n)); step(f"whole{n + 1}", lambda: batch(c, steps, ASK[5] + " Wide." * n, 100 + 10 * n))
    step("stop", lambda: stopped(c, steps, ASK[4], 200)); step("after", lambda: batch(c, steps, ASK[0], 7, 1))


def end(srv):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); return
        except Exception: pass


def fetch():
    want = {MODELS[x[2]][0]["model_path"]: MODELS[x[2]][0]["gguf_filename"] for x in a.arms.split(",")}
    want = list(want.items()) + ([("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")] if any(x[1] in "LR" for x in a.arms.split(",")) else [])
    for repo, f in want:
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([repo, f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()


def serve(arm, be):
    from studio_client import StudioClient
    x = {"arm": arm, "n": len(r["runs"]) + 1, "at_min": round(mins(), 1), "steps": {}}; r["runs"].append(x); lp = tmp / f"server_{x['n']}.log"; helpers = []; bs = tmp / f"ballast_{x['n']}.jsonl"
    try:
        if arm[1] in "LR":
            v = psutil.virtual_memory()
            if v.total >> 20 < 40000 or (v.total - v.available) >> 20 > 30000: raise RuntimeError("too small, or somebody else works here")
            for cmd in (["gtt_hold.py", "--leave", "7500" if arm[1] == "L" else "15500"], ["ballast.py", "--free", "11500" if arm[1] == "L" else "19000", "--state", str(bs)]):
                q = subprocess.Popen([sys.executable, str(H / cmd[0]), *cmd[1:]], stdout = subprocess.PIPE, text = True, env = dict(os.environ, BALLAST_ANYWHERE = "1")); helpers.append(q); said = q.stdout.readline().strip()
                if not said.startswith("READY"): raise RuntimeError(f"{cmd[0]}: {said}")
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, R44Y_CARD = CARD[arm[1]], UNSLOTH_SD_CPP_WINDOWS_ROCM = "0", R44Y_PC = {"L": "15600,7800", "R": "31500,15700"}.get(arm[1], "0,0"), PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be), *filter(None, [os.environ.get("R22I_PYDEPS")])]), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([sys.executable, str(H / "light_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(8); body(c, x, srv)
        finally: x["server_exit_before_stop"] = srv.poll(); end(srv)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally:
        for q in helpers: x.setdefault("helpers_alive", []).append(q.poll() is None); q.kill(); q.wait()
        if bs.exists(): x["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()][-3:]
        L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]
        x["events"] = [l[:500] for l in L if KEEP.search(l)][:200]; x["log_tail"] = [l[:300] for l in L][-50:]; save(); print(arm, x.get("error"), x.get("argv"), flush = True); time.sleep(4)


try:
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "def _only_shares_the_ram" in (d / "core/inference/sd_cpp_backend.py").read_text(encoding = "utf-8") for k, d in (("P", head), ("M", base))}
        if r["trees"] != {"P": True, "M": False}: raise RuntimeError(f"wrong trees {r['trees']}")
        fetch()
        for arm in a.arms.split(","): serve(arm, {"P": head, "M": base}[arm[0]])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round(mins(), 1); r["done"] = True; save(); print("done", r["min"], "min", r.get("error"))
