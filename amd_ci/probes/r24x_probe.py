#!/usr/bin/env python3
"""Radeon 8060S, Windows: pictures over Studio's HTTP routes, everything on Auto, with the file cache full or empty when the load starts.
--cells NAME:MODEL:SIDE:STATE:PICTURES[:ENV],...   MODEL h3i / krea; SIDE b (base) / h (head); STATE dl (first start: brings the files, never counted) / full (112 GB of other files read, under 1 GiB of pages free) / empty; ENV K=V joined by +.
The Images page is open for 10 s, then the state is made, then Load is sent."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent; H = H / "r24x"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--cells", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R24X_LIMIT_MIN", "160")); r = {"state": a.state, "cells": a.cells, "runs": []}
tmp = Path(os.environ.get("R24X_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r24x"; tmp.mkdir(parents = True, exist_ok = True); pw = "r24x-" + secrets.token_hex(8); seen = set()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "PYTHONDONTWRITEBYTECODE"}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_PAGE_READ_AHEAD = "0")
os.environ.update(HF_HOME = env["HF_HOME"], HF_HUB_CACHE = env["HF_HUB_CACHE"])
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
NT = os.name == "nt"; MODEL = {"h3i": ("MiniMaxAI/MiniMax-H3-Image", dict(width = 2048, height = 2048, steps = 6, guidance = 1.0)), "krea": ("unsloth/Krea-2-Turbo", dict(width = 1024, height = 1024, steps = 8, guidance = 0.0))}; JUNK = float(os.environ.get("R24X_JUNK_GB", "112"))
PROMPTS = ["a red fox walks through fresh snow in a pine forest, soft morning light",
           "A street musician plays an acoustic guitar on a quiet square at dusk, warm lamps behind him, people walk past slowly.",
           "Waves roll onto a rocky beach under a cloudy sky, gulls cry, the camera moves slowly along the shore.",
           "A steam train crosses a stone bridge over a river valley, white smoke, wheels clatter on the rails.",
           "A woman in a yellow raincoat says 'It never rains like this in June' while she opens an umbrella on a city street.",
           "A blacksmith hammers a glowing horseshoe on an anvil in a dark workshop, sparks fly with every strike."]
KEEP = re.compile(r"free_pages|minimax_h3_image|prequant|host linear|transformer_quant: |card_room|fast_upload|h3_attn|h3_placement|gfx1151 video|\.loaded|out of memory|OutOfMemory|load_failed|safetensors reader|Traceback|\berror\b|hosted_fetch", re.I)
COUNTERS = [r"\Memory\Free & Zero Page List Bytes", r"\Memory\Available Bytes", r"\Memory\Pages Output/sec", r"\Paging File(_Total)\% Usage", r"\Memory\Committed Bytes", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec", r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage", r"\Processor Information(_Total)\% Processor Performance"]


def mem(cmd, *args):
    if not NT: return {"cmd": cmd, "skipped": "not Windows"}
    q = subprocess.run([sys.executable, str(H / "coldmem.py"), cmd, *map(str, args)], capture_output = True, text = True, timeout = 1200); line = next((l for l in q.stdout.splitlines() if l.startswith("COLDMEM ")), None)
    return json.loads(line[8:]) if line else {"cmd": cmd, "error": (q.stderr or q.stdout)[-400:]}


def prepare(state, x):
    t = time.time(); junk = tmp / "junk"
    if state == "full":
        if not junk.exists(): x["junk"] = mem("fill", junk, JUNK)
        x["mem"] = mem("fill", junk, JUNK)
    elif state == "empty": x["mem"] = mem("purge")
    elif state == "own":   # only this model's files in the cache, as after an earlier load
        mem("purge"); t1 = time.time(); n = 0
        for f in sorted({f.resolve() for f in (tmp / "hf/hub").rglob("*") if f.is_file() and f.stat().st_size > 50 << 20}):
            with open(f, "rb", buffering = 0) as g:
                while (k := len(g.read(16 << 20))): n += k
        x["own"] = {"gib": round(n / 2**30, 1), "s": round(time.time() - t1, 1)}; print(x["arm"], x["own"], flush = True); x["mem"] = mem("lists")
    else: x["mem"] = mem("lists")
    x["prepare_s"] = round(time.time() - t, 1); m = x["mem"]; print(x["arm"], state, {k: m.get(k) for k in ("zero_gib", "free_gib", "standby_gib", "available_gib", "read_s", "write_s", "purge", "error") if k in m}, flush = True); save()
    free = (m.get("zero_gib") or 0) + (m.get("free_gib") or 0)
    if NT and ((state == "full" and free > 1) or (state == "empty" and free < 60)): raise RuntimeError(f"state {state} not reached: {free} GiB free")


def picture(c, x, i):
    marks, on = [], [True]
    def poll():
        while on[0]:
            try: q = c.images_generate_progress(); e = (q.get("phase"), q.get("step"))
            except Exception: e = None
            if e and (not marks or tuple(marks[-1][1:]) != e): marks.append([round(time.time() - t, 2), *e])
            time.sleep(0.05)
    t = time.time(); th = threading.Thread(target = poll, daemon = True); th.start()
    try: g = c.images_generate(PROMPTS[i], timeout = 1800, seed = 1234 + i, **MODEL[x["model"]][1])
    finally: on[0] = False
    k = {"p": i, "s": round(time.time() - t, 2), "marks": marks}; th.join(5); x["clips"].append(k); d = c.images_file(g["images"][0]["id"]); out.with_name(f"{x['arm']}_{i}.png").write_bytes(d); k["seed"] = g["images"][0].get("seed")
    from studio_client import decode_png
    k["px"] = hashlib.sha256(decode_png(d).convert("RGB").tobytes()).hexdigest()[:16]
    s = [v[0] for v in marks if v[1] == "denoise" and v[2]]; z = [round(b - a, 2) for a, b in zip(s, s[1:])]; k["steps"] = z; k["step_median_s"] = sorted(z)[len(z) // 2] if z else None
    print(x["arm"], json.dumps({q: v for q, v in k.items() if q != "marks"}), "marks", marks[:3], marks[-3:], flush = True); save()


def cached(): return sum(v["bytes"] for v in hubpin.cache_state().values())


def stop(srv):
    if NT: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def counters(arm):
    f = out.with_name(f"counters_{arm}.csv")
    return subprocess.Popen(["typeperf", *COUNTERS, "-si", "1"], stdout = open(f, "w"), stderr = subprocess.STDOUT) if NT else None


def serve(arm, model, be, state, n, extra):
    from studio_client import StudioClient
    x = {"arm": arm, "model": model, "side": be[0], "state": state, "env": extra, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": round(shutil.disk_usage(tmp).free / 1e9, 1), "clips": []}; r["runs"].append(x)
    if x["at_min"] > LIM: x["error"] = "time limit"; save(); return x
    lp = tmp / f"server_{arm}.log"; home = tmp / extra.get("R24X_HOME", "home"); home.mkdir(exist_ok = True); srv = cnt = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be[1]), UNSLOTH_STUDIO_HOME = str(home), HF_ENDPOINT = PIN if state == "dl" else "https://huggingface.co", **extra, **({} if home in seen else {"UNSLOTH_STUDIO_PASSWORD": pw})); seen.add(home)
    try:
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be[1], env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); had = cached(); c.images_gallery(); time.sleep(10); prepare(state, x); cnt = counters(arm); t = time.time(); st = c.images_load(MODEL[model][0], timeout = 3000, poll = 0.1) or {}
        x["load"] = {"s": round(time.time() - t, 2), **{k: st.get(k) for k in ("engine", "device", "transformer_quant", "text_encoder_quant", "offload_policy", "attention_backend", "speed_optims")}}; print(arm, json.dumps(x["load"])[:600], flush = True); x["lists_after_load"] = mem("lists"); save()
        for i in range(n): picture(c, x, i)
        x["lists_after_pictures"] = mem("lists"); t = time.time(); c.request("POST", "/api/inference/images/unload", timeout = 600); x["unload_s"] = round(time.time() - t, 1)   # waits for the stored INT8 file
        x["fetched_mib"] = round((cached() - had) / 2**20, 1); print(arm, "fetched MiB", x["fetched_mib"], "hub", json.dumps(hubpin.cache_state())[:900], flush = True)
        if state == "dl":
            q, bad = hubpin.check_sha(T0); x["sha256"] = [q, bad]; print(arm, "sha256 checked", q, "wrong", bad, flush = True)
            if bad: raise RuntimeError(f"wrong sha256: {bad}")
        elif x["fetched_mib"] > 1: raise RuntimeError(f"{x['fetched_mib']} MiB fetched in a timed start")
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        time.sleep(1)
        for q in (cnt, srv):
            if q: stop(q)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["events"] = [l[:600] for l in L if KEEP.search(l)][:80]
        for l in x["events"]:
            if re.search("free_pages|card_room|fast_upload|minimax_h3_image|prequant|transformer_quant: ", l): print(arm, l[:420], flush = True)
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)
    return x


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "shared_radeon" in (d / "core/inference/diffusion_fast_load.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        PIN = hubpin.start(); bad = set()
        for cell in a.cells.split(","):
            name, model, side, state, n, *more = cell.split(":")
            if model in bad: r["runs"].append({"arm": name, "model": model, "error": "left out, an earlier start of this model failed"}); continue
            x = serve(name, model, {"b": ("base", base), "h": ("head", head)}[side], state, int(n), dict(v.split("=", 1) for v in more[0].split("+")) if more else {})
            if x.get("error"): bad.add(model); r["void"] = f"{r.get('void') or ''} {name}: {x['error']}"[:900]; print("STOPPED", name, x["error"], flush = True)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"), r.get("void"))
