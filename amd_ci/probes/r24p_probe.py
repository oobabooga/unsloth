#!/usr/bin/env python3
"""Radeon 8060S, Windows: MiniMax-H3 clips over Studio's HTTP routes, everything on Auto, with the file cache full or empty at the load.
--cells NAME:SIDE:STATE:CLIPS[:ENV],...   SIDE b (base) / h (head); STATE dl (as the download leaves it) / full (112 GB of other files read) / empty / asis;
CLIPS STEPS[xFRAMES][pPROMPT][sSEED] joined by +; ENV K=V joined by + (R24P_KERNEL=1: another 16-bit attention kernel; R24P_HOME=NAME: an own Studio home, so no stored graphs of another kernel).   M:-:full:56 = a plain process takes 56 GiB of card memory in 1 GiB blocks."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; H = H / "r24p" if (H / "r24p").is_dir() else H; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--cells", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R24P_LIMIT_MIN", "160")); r = {"state": a.state, "cells": a.cells, "runs": []}
tmp = Path(os.environ.get("R24P_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r24p"; tmp.mkdir(parents = True, exist_ok = True); pw = "r24p-" + secrets.token_hex(8); seen = set()
import hubpin  # reads the runner's mirror from HF_ENDPOINT; files are fetched only in the first cell (state dl)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "PYTHONDONTWRITEBYTECODE"}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
NT = os.name == "nt"; MODEL = json.loads(os.environ.get("R24P_MODEL") or '{"model": "MiniMaxAI/MiniMax-H3"}'); SIZE = [int(v) for v in os.environ.get("R24P_SIZE", "864x480").split("x")]; JUNK = float(os.environ.get("R24P_JUNK_GB", "112"))
PROMPTS = ["a red fox walks through fresh snow in a pine forest, soft morning light",
           "A street musician plays an acoustic guitar on a quiet square at dusk, warm lamps behind him, people walk past slowly.",
           "Waves roll onto a rocky beach under a cloudy sky, gulls cry, the camera moves slowly along the shore.",
           "A steam train crosses a stone bridge over a river valley, white smoke, wheels clatter on the rails.",
           "A woman in a yellow raincoat says 'It never rains like this in June' while she opens an umbrella on a city street.",
           "A blacksmith hammers a glowing horseshoe on an anvil in a dark workshop, sparks fly with every strike."]
KEEP = re.compile(r"R24P kernels|free_pages|card_room|fast_upload|h3_attn|int8_attention|h3_placement|gfx1151 video|\.loaded|out of memory|OutOfMemory|load_failed|safetensors reader|Traceback|\berror\b|hosted_fetch", re.I)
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
    if NT and ((state == "full" and free > 12) or (state == "empty" and free < 60)): raise RuntimeError(f"state {state} not reached: {free} GiB free")


def frames(path):
    try:
        import av
        h = hashlib.sha256(); n = 0
        with av.open(str(path)) as c:
            for f in c.decode(video = 0): h.update(f.to_ndarray(format = "rgb24").tobytes()); n += 1
        return {"frames": n, "px": h.hexdigest()[:16]}
    except Exception as e: return {"px_error": repr(e)[:200]}


def clip(c, x, spec, i):
    m = re.fullmatch(r"(\d+)(?:x(\d+))?(?:p(\d+))?(?:s(\d+))?", spec); steps, n, pr, seed = int(m[1]), int(m[2] or 124), int(m[3] or 0), int(m[4] or 1)
    t = time.time(); k = {"spec": spec, "marks": []}; x["clips"].append(k); last = None
    c.video_generate(PROMPTS[pr], width = SIZE[0], height = SIZE[1], num_frames = n, steps = steps, seed = seed)
    while True:
        q = c.video_generate_progress(timeout = 120); now = time.time() - t; e = (q.get("phase"), q.get("step"))
        if e != last: k["marks"].append([round(now, 2), *e]); last = e
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    k["s"] = round(time.time() - t, 2)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    d = c.video_file(q["video"]["id"]); f = out.with_name(f"{x['arm']}_{i}_{spec}.mp4"); f.write_bytes(d); k["sha"] = hashlib.sha256(d).hexdigest()[:16]; k.update(frames(f))
    s = [v[0] for v in k["marks"] if v[1] == "denoise"]; g = sorted(b - z for z, b in zip(s, s[1:])); k["step_median_s"] = round(g[len(g) // 2], 2) if g else None
    print(x["arm"], json.dumps({z: v for z, v in k.items() if z != "marks"}), "marks", k["marks"][:3], k["marks"][-3:], flush = True); save()


def stop(srv):
    if NT: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def counters(arm):
    f = out.with_name(f"counters_{arm}.csv")
    return subprocess.Popen(["typeperf", *COUNTERS, "-si", "1"], stdout = open(f, "w"), stderr = subprocess.STDOUT) if NT else None


def take(arm, state, gib):
    x = {"arm": arm, "state": state, "at_min": round((time.time() - T0) / 60, 1)}; r["runs"].append(x)
    code = ("import json, sys, time, torch\ntorch.zeros(1, device = 'cuda'); torch.cuda.synchronize(); b, s = [], []\n"
            f"for i in range({gib}):\n t = time.perf_counter(); b.append(torch.empty(2**30, dtype = torch.uint8, device = 'cuda')); s.append(round(time.perf_counter() - t, 3))\n"
            "t = time.perf_counter()\nfor v in b: v.fill_(1)\ntorch.cuda.synchronize(); print(json.dumps({'take_s': round(sum(s), 2), 'fill_s': round(time.perf_counter() - t, 2), 'each': s}))")
    try:
        prepare(state, x); q = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 600); x["take"] = json.loads(q.stdout.strip().splitlines()[-1]) if q.returncode == 0 else {"error": q.stderr[-400:]}
    except Exception as e: x["error"] = repr(e)[:400]
    print(arm, x.get("take"), x.get("error"), flush = True); save()


def serve(arm, be, state, clips, extra):
    from studio_client import StudioClient
    x = {"arm": arm, "side": be[0], "state": state, "env": extra, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": round(shutil.disk_usage(tmp).free / 1e9, 1), "clips": []}; r["runs"].append(x)
    if x["at_min"] > LIM: x["error"] = "time limit"; save(); return x
    lp = tmp / f"server_{arm}.log"; home = tmp / extra.get("R24P_HOME", "home"); home.mkdir(exist_ok = True); srv = cnt = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    fetching = state == "dl"; os.environ["HF_HOME"] = env["HF_HOME"]; os.environ["HF_HUB_CACHE"] = env["HF_HUB_CACHE"]; before = hubpin.cache_state()
    e = dict(env, HF_ENDPOINT = hubpin.start() if fetching else hubpin.HUB, PYTHONPATH = str(be[1]), UNSLOTH_STUDIO_HOME = str(home), **extra, **({} if home in seen else {"UNSLOTH_STUDIO_PASSWORD": pw})); seen.add(home)
    try:
        srv = subprocess.Popen([sys.executable, *([str(H / "runk.py")] if extra.get("R24P_KERNEL") else []), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be[1], env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); prepare(state, x); cnt = counters(arm); t = time.time(); kw = dict(MODEL); st = c.video_load(kw.pop("model"), timeout = 3000 if fetching else 900, poll = 0.1, **kw) or {}
        x["load"] = {"s": round(time.time() - t, 2), **{k: st.get(k) for k in ("engine", "device", "transformer_quant", "offload_policy", "attention_backend", "speed_optims")}}; print(arm, json.dumps(x["load"])[:600], flush = True); save()
        for i, spec in enumerate(clips): clip(c, x, spec, i)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        time.sleep(1)
        for q in (cnt, srv):
            if q: stop(q)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        now = hubpin.cache_state(); x["fetched_mib"] = round((sum(v["bytes"] for v in now.values()) - sum(v["bytes"] for v in before.values())) / 2**20, 1); print(arm, "fetched MiB", x["fetched_mib"], flush = True)
        x["events"] = [l[:600] for l in L if KEEP.search(l)][:50]
        for l in x["events"]:
            if re.search("free_pages|card_room|fast_upload|h3_attn|gfx1151 video|h3_placement", l): print(arm, l[:420], flush = True)
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)
    return x


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "shared_radeon" in (d / "core/inference/video.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]; r["default_on"] = "_enabled(GFX1151_WIN_RACE_ENV)" in (head / "core/inference/video_minimax_h3_attn.py").read_text(encoding = "utf-8"); assert r["default_on"]
        for cell in a.cells.split(","):
            name, side, state, what, *more = cell.split(":")
            if side == "-": take(name, state, int(what)); continue
            x = serve(name, {"b": ("base", base), "h": ("head", head)}[side], state, [] if what == "0" else what.split("+"), dict(v.split("=", 1) for v in more[0].split("+")) if more else {})
            if x.get("error") == "time limit": continue
            did = any("diffusion.free_pages:" in l for l in x.get("events", []))
            if NT and (x.get("error") or (state == "full" and did != (side == "h"))): r["void"] = f"{name}: {x.get('error') or 'room made: ' + str(did)}"; print("STOPPED", r["void"], flush = True); break
            want = side == "h" and x["env"].get("UNSLOTH_H3_VIDEO_GFX1151_WIN_RACE") != "0"; got = any("INT8 probe ok=True" in l for l in x.get("events", []))
            if NT and what != "0" and want != got: r["void"] = f"{name}: INT8 attention {got}, wanted {want}"; print("STOPPED", r["void"], flush = True); break
            if NT and state != "dl" and x["fetched_mib"] > 8: r["void"] = f"{name}: fetched {x['fetched_mib']} MiB in a timed cell"; print("STOPPED", r["void"], flush = True); break
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"), r.get("void"))
