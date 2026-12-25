#!/usr/bin/env python3
"""Radeon 8060S: MiniMax-H3 INT8 clips with a LoRA against without one, main (b) and the change (h), over Studio's HTTP routes, all on Auto.
--cells NAME:SIDE:STATE:CLIPS,...   STATE empty / asis; CLIPS = on or off, joined by +: the LoRA is switched in the loaded model between two clips. --steps per clip."""
import argparse, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; H = H / "r25v" if (H / "r25v").is_dir() else H; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--cells", default = ""); p.add_argument("--steps", type = int, default = 6)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R25V_LIMIT_MIN", "160")); r = {"state": a.state, "cells": a.cells, "runs": []}
tmp = Path(os.environ.get("R25V_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r25v"; tmp.mkdir(parents = True, exist_ok = True); pw = "r25v-" + secrets.token_hex(8); seen = set()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "PYTHONDONTWRITEBYTECODE"}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
NT = os.name == "nt"; MODEL = json.loads(os.environ.get("R25V_MODEL") or '{"model": "MiniMaxAI/MiniMax-H3"}'); SIZE = [int(v) for v in os.environ.get("R25V_SIZE", "864x480").split("x")]; JUNK = float(os.environ.get("R25V_JUNK_GB", "112"))
PROMPT = "camera motion, an elderly potter shapes a clay bowl on a spinning wheel in a sunlit workshop, hands wet with clay"
LORA = [("Jojocodex/minimax-h3-Camera-Motion-lora:camera_motion_h3_lora_v1_1000_pruned.safetensors", 1.0)]
KEEP = re.compile(r"R25V count|lora|recompil|int8|free_pages|card_room|fast_upload|h3_attn|h3_placement|gfx1151 video|\.loaded|out of memory|OutOfMemory|load_failed|safetensors reader|Traceback|\berror\b|hosted_fetch", re.I)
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


def load(c, x, on):
    t = time.time(); kw = dict(MODEL); st = c.video_load(kw.pop("model"), timeout = 5400, poll = 0.1, **({"loras": LORA} if on else {}), **kw) or {}
    x.setdefault("loads", []).append({"on": on, "s": round(time.time() - t, 2), "specs": st.get("baked_lora_specs"), **{k: st.get(k) for k in ("transformer_quant", "lora_fuse", "offload_policy", "attention_backend", "speed_optims")}}); print(x["arm"], json.dumps(x["loads"][-1])[:700], flush = True); save()


def clip(c, x, spec, i):
    t = time.time(); k = {"spec": spec, "marks": []}; x["clips"].append(k); last = None
    c.video_generate(PROMPT, width = SIZE[0], height = SIZE[1], num_frames = 124, steps = a.steps, seed = 101)
    while True:
        q = c.video_generate_progress(timeout = 120); now = time.time() - t; e = (q.get("phase"), q.get("step"))
        if e != last: k["marks"].append([round(now, 2), *e]); last = e
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    k["s"] = round(time.time() - t, 2)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    d = c.video_file(q["video"]["id"]); f = out.with_name(f"{x['arm']}_{i}_{spec}.mp4"); f.write_bytes(d); k["sha"] = hashlib.sha256(d).hexdigest()[:16]; k.update(frames(f))
    s = [v[0] for v in k["marks"] if v[1] == "denoise"]; g = [b - z for z, b in zip(s, s[1:])]; k["steps_s"] = [round(v, 2) for v in g]; k["first_s"] = k["steps_s"][0] if g else None; d = next((v[0] for v in k["marks"] if v[1] == "decode"), None)
    k["later_s"] = round((d - s[2]) / (a.steps - 2), 3) if d and len(s) > 2 else None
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


def serve(arm, be, state, clips, extra):
    from studio_client import StudioClient
    x = {"arm": arm, "side": be[0], "state": state, "env": extra, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": round(shutil.disk_usage(tmp).free / 1e9, 1), "clips": []}; r["runs"].append(x)
    if x["at_min"] > LIM: x["error"] = "time limit"; save(); return x
    lp = tmp / f"server_{arm}.log"; home = tmp / extra.get("R25V_HOME", "home"); home.mkdir(exist_ok = True); srv = cnt = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be[1]), UNSLOTH_STUDIO_HOME = str(home), **extra, **({} if home in seen else {"UNSLOTH_STUDIO_PASSWORD": pw})); seen.add(home)
    try:
        srv = subprocess.Popen([sys.executable, str(H / "count.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be[1], env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); prepare(state, x); cnt = counters(arm)
        for i, spec in enumerate(clips):
            if i == 0 or spec != clips[i - 1]: load(c, x, spec == "on")
            clip(c, x, spec, i)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        time.sleep(1)
        for q in (cnt, srv):
            if q: stop(q)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["events"] = [l[:600] for l in L if KEEP.search(l)][:160]
        for l in x["events"]:
            if re.search("R25V count|lora|free_pages|card_room|fast_upload|h3_attn|gfx1151 video|h3_placement", l): print(arm, l[:420], flush = True)
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)
    return x


def judge():
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2; v = {}
    for side in ("base", "head"):
        X = [x for x in r["runs"] if x.get("side") == side]
        for spec in ("on", "off"):
            K = [k for x in X for k in x["clips"] if k["spec"] == spec and k.get("later_s")]
            if K: v[f"{side}_{spec}"] = {"later_s": [k["later_s"] for k in K], "median": round(med([k["later_s"] for k in K]), 3), "first_s": [k["first_s"] for k in K], "clip_s": [k["s"] for k in K], "px": sorted({k.get("px") or "?" for k in K})}
        n = [int(m[1]) for x in X for e in x.get("events", []) for m in [re.search(r"lora products (\d+)", e)] if m]; v[f"{side}_lora_products"] = max(n or [0]); v[f"{side}_shared_rotation"] = sorted({e[-160:] for x in X for e in x.get("events", []) if "one ConvRot" in e})
    share = lambda s: round(100 * (1 - v[f"{s}_off"]["median"] / v[f"{s}_on"]["median"]), 2) if f"{s}_on" in v and f"{s}_off" in v else None
    v["lora_share_of_a_step_pct"] = {s: share(s) for s in ("base", "head")}
    if "head_on" in v and "base_on" in v: v["change_with_lora_pct"] = round(100 * (v["head_on"]["median"] / v["base_on"]["median"] - 1), 2)
    return v


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "_install_lora_addmm" in (d / "core/inference/video_lora.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        for cell in a.cells.split(","):
            name, side, state, what, *more = cell.split(":")
            x = serve(name, {"b": ("base", base), "h": ("head", head)}[side], state, what.split("+"), dict(v.split("=", 1) for v in more[0].split("+")) if more else {})
            if x.get("error"): r["void"] = f"{name}: {x['error']}"; print("STOPPED", r["void"], flush = True); break
        r["verdict"] = judge(); print("VERDICT", json.dumps(r["verdict"], indent = 1), flush = True)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"), r.get("void"))
