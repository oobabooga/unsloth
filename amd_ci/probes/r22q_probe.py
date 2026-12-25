#!/usr/bin/env python3
"""MiniMax-H3 INT8 video on gfx1151: INT8 attention for clips from references and for long clips. plan.txt: "clips" = the attention alone, then clips of main against the change; "quality KIND N" = change, main and main with another 16-bit kernel (the noise floor) on the same prompts and seeds."""
import argparse, base64, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r22q"; sys.path.insert(0, str(HERE))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--head"); p.add_argument("--python", default = sys.executable); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R22Q_LIMIT_MIN", "190")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("R22Q_TMP") or "/tmp") / "r22q"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22q-" + secrets.token_hex(8); fresh = [True]; ctl = tmp / "real.txt"; ctl.write_text("0")
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = os.environ.get("R22Q_HF") or str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); mins = lambda: round((time.time() - T0) / 60, 1); STUB = bool(os.environ.get("R22Q_STUB")); GB = 1e9
KEEP = re.compile(r"h3_attn|tile race|flash_attn|video\.loaded|out of memory|OutOfMemory|load_failed|offload|refus|Traceback|Error", re.I)
PICS = {n: base64.b64encode((HERE / f"{n}.png").read_bytes()).decode() for n in ("ref_boat", "ref_butterfly")}
P = json.loads((HERE / "prompts.json").read_text())


def clip(c, x, name, mem, prompt, seed, size, frames, steps, pic = None, real = 0, est = 0):
    if mins() + est > LIM: raise RuntimeError(f"time limit before {name}: {mins()} min")
    ctl.write_text(str(real)); n0 = len(mem.read_text().splitlines()) if mem.exists() else 0; t = time.time(); phases = []; k = {"name": name, "seed": seed, "size": size, "frames": frames, "steps": steps}; x["clips"].append(k)
    try:
        c.video_generate(prompt, width = size[0], height = size[1], num_frames = frames, steps = steps, seed = seed, **({"reference_images": [PICS[pic]]} if pic else {}))
        while True:
            q = c.video_generate_progress(timeout = 300)
            if not phases or phases[-1][1] != q.get("phase"): phases.append([time.time(), q.get("phase")])
            if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
            if time.time() - t > 10800: raise SystemError("clip timeout")   # ends the server: a later clip would only watch this one
            time.sleep(0.3)
        if q.get("phase") != "completed": k["error"] = str(q.get("error"))[:600]
        else: d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm']}_{name}_{seed}.mp4").write_bytes(d); k["mp4"] = hashlib.sha256(d).hexdigest()[:16]
    except (Exception, SystemError) as e: k["error"] = str(getattr(e, "detail", e))[:600]; k["fatal"] = isinstance(e, SystemError)
    k["s"] = round(time.time() - t, 1); L = [json.loads(l) for l in mem.read_text().splitlines()[n0:]] if mem.exists() else []; ends = [q[0] for q in phases[1:]] + [time.time() + 9]
    k["forwards"] = [l for l in L if l["kind"].startswith("forward")]; k["real"] = [l for l in L if l["kind"] == "real"]
    k["phases"] = [[ph, round(e - s, 1), round(max([l["peak"] for l in L if s <= l["t"] < e + 0.5 and "peak" in l] or [0]) / GB, 2)] for (s, ph), e in zip(phases, ends)]
    print("CLIP", x["arm"], name, k["s"], "s", k.get("error", "ok"), k["phases"], "at", mins(), "min", flush = True)
    for f in k["forwards"]: print("STEP", x["arm"], name, {q: f.get(q) for q in ("rows", "s", "peak", "reserved", "real", "calls", "error")}, flush = True)
    for f in k["real"]: print("REAL", x["arm"], name, json.dumps({q: f[q] for q in ("forward", "block", "rows", "int8_ms", "bf16_ms", "err")}), flush = True)
    save()
    if k.get("fatal"): raise RuntimeError("clip timeout: the clips after it were not run")


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(60); return
        except Exception: pass


def serve(arm, tree, body, task = None, extra = None):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": [], "at_min": mins(), "env": extra}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; mem = tmp / f"mem_{arm}.jsonl"; mem.unlink(missing_ok = True); srv = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(tree), R22Q_MEM = str(mem), R22Q_REAL = str(ctl), **(extra or {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    try:
        srv = subprocess.Popen([a.python, str(HERE / "run_measured.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); t = time.time(); st = c.video_load("MiniMaxAI/MiniMax-H3", timeout = 5400, poll = 0.5, **({"h3_task": task} if task else {})) or {}
        x["load"] = {"s": round(time.time() - t, 1), "int8_attention": "h3_int8_attention" in (st.get("speed_optims") or []), **{k: st.get(k) for k in ("h3_task", "transformer_quant", "attention_backend", "offload_policy")}}; print("LOAD", arm, x["load"], flush = True); save(); body(c, x, mem)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if srv: time.sleep(1); stop(srv)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["events"] = [l[:700] for l in L if KEEP.search(l)][-60:]; print("EVENTS", arm, *x["events"][-30:], sep = "\n", flush = True)
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-40:]; print("ERROR", arm, x["error"], *x["log_tail"][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)
    return x


SMALL, LARGE = (864, 480), (1344, 768)
def pic(real = 0): return lambda c, x, mem: clip(c, x, "picture_5s", mem, P["ref"][0]["prompt"], 11, SMALL, 124, 6, P["ref"][0]["picture"], real, 8)
def main_clips(base, head):
    for arm, tree, real in (("M1", base, 0), ("P1", head, 6), ("P2", head, 0), ("M2", base, 0)): serve(arm, tree, pic(real), "ref2va")
    t = P["text"][0]["prompt"]
    serve("M3", base, lambda c, x, mem: clip(c, x, "large_5s", mem, t, 11, LARGE, 124, 5, est = 18))
    def new(c, x, mem): clip(c, x, "large_5s", mem, t, 11, LARGE, 124, 5, real = 5, est = 14); clip(c, x, "large_10s", mem, t, 11, LARGE, 243, 4, real = 4, est = 38)
    serve("P3", head, new)
    serve("M4", base, lambda c, x, mem: clip(c, x, "large_10s", mem, t, 11, LARGE, 243, 3, est = 36))
    # one line per clip: the 16-bit start steps, the later steps without the one that also ran the comparison
    for x in r["runs"]:
        for k in x["clips"]:
            s = [f["s"] for f in k["forwards"] if f.get("s")]; k["later"] = [f["s"] for f in k["forwards"][2:] if not f.get("real")]; print("SUMMARY", x["arm"], k["name"], {"rows": max([f["rows"] for f in k["forwards"]] or [0]), "first": s[:1], "second": s[1:2], "later": k["later"], "peak_gb": round(max([f.get("peak") or 0 for f in k["forwards"]] or [0]) / GB, 2)}, flush = True)
def match(head, n):
    """Error of INT8 on the real inputs, like for like: same model, prompt, seed, step count and forward (5 of 5), only the rows differ. 0: 864x480 5 s against 1344x768 5 s, three prompts; 1: 1344x768 10 s, two prompts."""
    def body(c, x, mem):
        for q in P["text"][:2 if n else 3]:
            for name, size, frames, est in ((("large_10s", LARGE, 243, 55),) if n else (("small_5s", SMALL, 124, 8), ("large_5s", LARGE, 124, 20))): clip(c, x, f"{q['id']}-{name}", mem, q["prompt"], 11, size, frames, 5, None, 5, est)
    serve("P", head, body)
def quality(base, head, kind, n):
    """ref N: three clips from a picture at 864x480, all three arms; text N: one clip at 1344x768, change and main; textk N: the noise floor of two of those clips (renders of one configuration are the same on every runner)."""
    ref = kind == "ref"; rows = P["ref" if ref else "text"]; ids = range(3 * n, 3 * n + 3) if ref else [n] if kind == "text" else [2 * n + 1] if kind == "textk1" else [2 * n, 2 * n + 1]; pick = [rows[i % len(rows)] | {"seed": 11 + i // len(rows)} for i in ids]
    def body(c, x, mem):
        clip(c, x, "warm", mem, rows[0]["prompt"], 1, SMALL, 124, 2, rows[0].get("picture"), 0, 5)
        for q in pick: clip(c, x, q["id"], mem, q["prompt"], q["seed"], SMALL if ref else LARGE, 124, 20, q.get("picture"), 0, 16 if ref else 60)
    arms = {"X": (head, None), "OFF": (base, None), "K": (base, {"UNSLOTH_DIFFUSION_ROCM_FLASH": "1"})}
    for arm in {"ref": ("X", "OFF", "K"), "text": ("X", "OFF"), "textk": ("K",), "textk1": ("K",)}[kind]: serve(arm, arms[arm][0], body, "ref2va" if ref else None, arms[arm][1])


rc = 1
try:
    if a.state == "head":
        head = Path(a.head) if a.head else Path(a.checkout).resolve() / "studio" / "backend"; base = Path(a.base) if a.base else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "LONG_VIDEO_ARCHS" in (d / "core/inference/video_minimax_h3_attn.py").read_text(encoding = "utf-8") for k, d in (("head", head), ("base", base))}; assert r["trees"] == {"head": True, "base": False} or STUB, r["trees"]
        plan = (HERE / "plan.txt").read_text().split(); r["plan"] = plan
        if plan[0] in ("clips", "attn"):
            t = subprocess.run([a.python, str(HERE / "attn.py"), str(out.with_name("attn.json"))], env = dict(env, R22Q_BACKEND = str(head), PYTHONPATH = str(head)), text = True, timeout = 2700); r["attn_rc"] = t.returncode; print("ATTN rc", t.returncode, mins(), "min", flush = True); save()
            if plan[0] == "attn": r["runs"].append({"arm": "attn", "clips": [], **({} if t.returncode == 0 else {"error": "did not pass"})})
            elif t.returncode == 0 or STUB: main_clips(base, head)
            else: print("STOP: the attention alone did not pass, no clips", flush = True)
        elif plan[0] == "match": match(head, int(plan[1]))
        else: quality(base, head, plan[1], int(plan[2]))
        bad = [x["arm"] for x in r["runs"] if x.get("error") or any(k.get("error") for k in x["clips"])]; r["bad"] = bad; rc = 0 if r["runs"] and not bad else 2
    else: rc = 0
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = mins(); save(); print("R22Q_DONE", "rc", rc, r["min"], "min", r.get("error"), r.get("bad"), flush = True); sys.exit(rc if not a.checkout else 0)
