#!/usr/bin/env python3
"""Radeon 8060S: whole clips through Studio, main's tree against the patched one. --plan MODEL:TREE:STEPS+STEPS,... one server per entry."""
import argparse, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r32o"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
WIN = os.name == "nt"; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r32oc"; tmp.mkdir(parents = True, exist_ok = True); pw = "r32o-" + secrets.token_hex(8); O = out.parent / "r32o"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); base = head.parent / "base"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
MODELS = {"wan": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf", dict(width = 1280, height = 704, num_frames = 49)), "ltx": ("unsloth/LTX-2.5-GGUF", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", dict(width = 1280, height = 704, num_frames = 121))}
FOX = "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming."


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL); srv.wait(60); return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(n, model, tree, steps):
    from studio_client import StudioClient
    name = f"{n}_{model}_{tree}"; x = {"name": name, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{name}.log"; be = {"main": base, "patch": head}[tree] / "studio" / "backend"; repo, gguf, size = MODELS[model]
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{tree}"; (uh / "studio").mkdir(parents = True, exist_ok = True)  # one home per tree: the second server of a tree finds its kernels
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be) + os.pathsep + str(H), CLIP_MEMLOG = str(O / f"mem_{name}.txt"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), **({} if (uh / "studio" / "set").exists() else {"UNSLOTH_STUDIO_PASSWORD": pw}), **({} if WIN else {"HOME": str(uh), "XDG_CACHE_HOME": str(uh / ".cache")}))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); (uh / "studio" / "set").touch(); t = time.time(); c.video_load(repo, gguf_filename = gguf, timeout = 2700, poll = 0.3); x["load_s"] = round(time.time() - t, 1); print(name, "LOAD", x["load_s"], flush = True); save()
        for i, k in enumerate(steps):
            y = {"steps": k, "i": i}; x["clips"].append(y); t = time.time(); y["t0"] = round(t, 2); ph = []; c.video_generate(FOX, seed = 7, steps = k, **size)
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not ph or ph[-1][0] != q.get("phase"): ph.append((q.get("phase"), round(time.time() - t, 2)))
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 1800 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.2)
            y["s"] = round(time.time() - t, 1); y["phases"] = ph
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            (O / f"{name}_{i}.mp4").write_bytes(c.video_file(q["video"]["id"])); print(name, json.dumps(y), flush = True); save()
            if i == 0:  # the kernels of the first clip are built beside it: wait until that is over
                w = time.time()
                while time.time() - w < 900:
                    s = log(); m = re.findall(r"prebuilding (\d+) conv3d variants", s); d = re.findall(r"prebuild child: \[(\d+)/(\d+)\]", s)
                    if not m or (d and d[-1][0] == d[-1][1]): break
                    time.sleep(3)
                time.sleep(25); x["build_wait_s"] = round(time.time() - w, 1)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in log().splitlines() if "assword" not in l and pw not in l] if lp.exists() else []; (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch; r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True); assert (base / "studio").is_dir(), base
    for n, q in enumerate(a.plan.split(",")): m, t, s = q.split(":"); serve(n, m, t, [int(v) for v in s.split("+")])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
