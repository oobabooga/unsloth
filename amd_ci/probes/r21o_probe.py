#!/usr/bin/env python3
"""Probe R21o: LTX-2.5 GGUF UD-Q4_K_XL, 1280x704, 121 frames, on the chip this runs on. M = base checkout, P = head checkout, both with default settings.
Linux: R (the 16-bit GGUF on the base checkout), M, P, eight prompts each; the clips are the result. Windows: one load that only fetches files, then M P P M, three clips each.
A new server per arm. The base state only names the card."""
import argparse, glob, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r21o"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--mode", default = "clips")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R21O_LIMIT_MIN", "182")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r21o"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r21o-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PROMPTS = [
    "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.",
    "A paper boat drifts down a rain-soaked city gutter at dusk, neon reflections rippling; distant traffic and rain patter.",
    "A glassblower turns a glowing orange vase over a furnace in a dim workshop, sparks drifting; the roar of the flame.",
    "A wooden sailing boat leans into the wind on a bright blue bay, spray over the bow; flapping canvas and gulls.",
    "A brown horse gallops along a wet beach at sunset, sand flying from its hooves; steady hoofbeats and surf.",
    "A baker pulls a tray of round loaves out of a brick oven and sets it on a floury table; crackling crust and quiet kitchen noise.",
    "A yellow tram climbs a steep cobbled street between tiled houses, people wait at the stop; a bell and grinding wheels.",
    "A campfire burns beside a mountain lake at night, embers rising towards the stars; crackling wood and crickets.",
]
KEEP = re.compile(r"NOISE|gguf_w8a8|video\.loaded|parity probe|out of memory|OutOfMemory|load_failed|patch: skipping|offload|compiled dequant|IMPORT_ORDER", re.I)

FIRST = 3 if a.mode == "rest" else 0  # the first three prompts were rendered by the speed run


def stop(srv):
    try:
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL) if not WIN else srv.kill()
        except Exception: pass


def used_mib():
    t = 0
    for f in glob.glob("/sys/class/drm/card*/device/mem_info_*_used"):
        if f.rsplit("/", 1)[1] in ("mem_info_vram_used", "mem_info_gtt_used"): t += int(open(f).read())
    return t >> 20


def hip_files():
    """The HIP runtime every other Python process of this PC has loaded."""
    if not WIN: return sorted({l.split()[-1] for f in glob.glob("/proc/[0-9]*/maps") for l in _read(f) if "libamdhip64" in l})
    c = "Get-Process python* | Where-Object { $_.Id -ne %d } | ForEach-Object { $_.Modules } | Where-Object { $_.ModuleName -like 'amdhip64*' } | ForEach-Object { $_.FileName + ' ' + $_.FileVersionInfo.FileVersion }" % os.getpid()
    q = subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output = True, text = True, timeout = 120)
    return sorted(set(q.stdout.split("\n"))) + ([q.stderr[:200]] if q.stderr else [])


def _read(f):
    try: return open(f).read().splitlines()
    except OSError: return []


def progress(c):
    end = time.time() + 600
    while True:
        try: return c.video_generate_progress(timeout = 60)
        except Exception:
            if time.time() > end: raise
            time.sleep(2)


def redraw(d):
    """After clip 0: check that a plain redraw gives the recorded noise of seed 1234, then draw the same shapes for the other seeds."""
    own = out.parent / "noise"; fs = sorted(own.glob("1234_*.pt"), key = lambda f: int(f.stem.split("_")[1])); L = [torch.load(f, weights_only = True) for f in fs]; same = None
    for s in range(1234, 1242):
        g = torch.Generator(device = "cuda").manual_seed(s); X = [torch.randn(tuple(v.shape), generator = g, device = "cuda", dtype = v.dtype).cpu() for v in L]
        if s == 1234: same = [torch.equal(u, v) for u, v in zip(X, L)]
        [torch.save(v, own / f"{s}_{i}.pt") for i, v in enumerate(X) if s > 1234]
    r["noise"] = {"draws": [[list(v.shape), str(v.dtype)] for v in L], "redraw_equal": same, "units": torch.cuda.get_device_properties(0).multi_processor_count, "mb": sum(f.stat().st_size for f in own.iterdir()) >> 20}; print(r["noise"], flush = True); save()


def serve(n, arm, be, clips):
    from studio_client import StudioClient
    x = {"n": n, "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{n}_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = os.pathsep.join((str(H / "site"), str(be))), **({"UNSLOTH_DIFFUSION_HOST_RAM_CHECK": "0"} if arm == "R" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    if a.mode == "noise": e.update(R21O_NOISE = str(out.parent / "noise"), R21O_OWN = str(out.parent / "noise"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); x["hip_before_load"] = hip_files(); time.sleep(10); t = time.time(); st = c.video_load("unsloth/LTX-2.5-GGUF", gguf_filename = f"distilled/ltx-2.5-22b-distilled-{'BF16' if arm == 'R' else 'UD-Q4_K_XL'}.gguf", memory_mode = "auto", **({"allow_oversized_load": True} if arm == "R" else {}), timeout = 6000, poll = 0.3); x["load_s"] = round(time.time() - t, 1)
        st = c.video_status(); x["hip"] = hip_files(); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_mode", "speed_optims", "transformer_quant")}; print(n, arm, x["load_s"], x["status"], flush = True); save()
        for i in range(FIRST, FIRST + clips):
            if (time.time() - T0) / 60 > LIM: x["error"] = "time"; break
            t = time.time(); c.video_generate(PROMPTS[i], width = 1280, height = 704, num_frames = 121, seed = 1234 + i); seen = {}; top = 0
            while True:
                q = progress(c); top = max(top, used_mib())
                if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], time.time() - t)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 2400: raise RuntimeError("clip timeout")
                time.sleep(0.25)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            s = round(time.time() - t, 1); ks = sorted(seen); x["clips"].append({"p": i, "s": s, "used_mib": top, "steps_at": [round(seen[k], 1) for k in ks]}); print(n, arm, i, x["clips"][-1], flush = True); save()
            d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"])
            out.with_name(f"clip_{n}_{arm}_p{i}.mp4").write_bytes(d)
            if a.mode == "noise" and i == 0: redraw(out)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:120]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-15:]
        save(); print(json.dumps(x)[:3000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: '"gfx1151"' in (d / "core/inference/diffusion_gguf_w8a8.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}
        r["disk_free_gb"] = [shutil.disk_usage(tmp).free // 10**9]
        for n, (arm, clips) in enumerate([("M", 2)] if a.mode == "noise" else [("P", 1), ("M", 1)] if a.mode == "hip" else [("P", 5), ("M", 5)] if a.mode == "rest" else [("M", 0), ("M", 3), ("P", 3), ("P", 3), ("M", 3)] if WIN else [("R", 8), ("M", 8), ("P", 8)]):
            serve(n, arm, head if arm == "P" else base, clips)
            if arm == "R":  # 42 GB that nothing else reads
                for f in (tmp / "hf").rglob("*BF16.gguf"): os.path.realpath(f) != str(f) and os.unlink(os.path.realpath(f)); f.unlink()
            r["disk_free_gb"].append(shutil.disk_usage(tmp).free // 10**9)
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
