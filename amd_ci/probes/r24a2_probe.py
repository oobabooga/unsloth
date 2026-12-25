#!/usr/bin/env python3
"""Probe R24a2: LTX-2.5 GGUF, 1280x704, 121 frames, 24 new clips (r24a2/clips.py) on gfx1151, all from the head checkout.
--mode truth: R = the 16-bit file, 24 clips, and the starting noise written to noise/. --mode pair: M (INT8 switched off) and P (default = INT8), UD-Q4_K_XL, M P P M, 12 clips per start.
A new server per start. The base state only names the card."""
import argparse, glob, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r24a2"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--mode", default = "pair")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R24A2_LIMIT_MIN", "182")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24a2"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r24a2-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
from clips import CLIPS
NOISE = (out.parent if a.mode == "truth" else tmp) / "noise"
KEEP = re.compile(r"NOISE|gguf_w8a8|video\.loaded|parity probe|out of memory|OutOfMemory|load_failed|patch: skipping|offload|compiled dequant|IMPORT_ORDER", re.I)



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


def serve(n, arm, be, first, clips):
    from studio_client import StudioClient
    x = {"n": n, "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{n}_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = os.pathsep.join((str(H / "site"), str(be))), **({"UNSLOTH_DIFFUSION_HOST_RAM_CHECK": "0"} if arm == "R" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    e.update(R21O_NOISE = str(NOISE), R21O_OWN = str(NOISE))  # the first clip of a seed writes its noise, every later one must draw the same
    if arm != "P": e["UNSLOTH_DIFFUSION_GGUF_W8A8"] = "0"
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); x["hip_before_load"] = hip_files(); time.sleep(10); t = time.time(); st = c.video_load("unsloth/LTX-2.5-GGUF", gguf_filename = f"distilled/ltx-2.5-22b-distilled-{'BF16' if arm == 'R' else 'UD-Q4_K_XL'}.gguf", memory_mode = "auto", **({"allow_oversized_load": True} if arm == "R" else {}), timeout = 6000, poll = 0.3); x["load_s"] = round(time.time() - t, 1)
        st = c.video_status(); x["hip"] = hip_files(); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_mode", "speed_optims", "transformer_quant")}; print(n, arm, x["load_s"], x["status"], flush = True); save()
        if ("gguf_int8_matmul" in (x["status"]["speed_optims"] or [])) != (arm == "P"): raise RuntimeError("wrong path: " + str(x["status"]["speed_optims"]))
        for i in range(first, first + clips):
            if (time.time() - T0) / 60 > LIM: x["error"] = "time"; break
            t = time.time(); c.video_generate(CLIPS[i][0], width = 1280, height = 704, num_frames = 121, seed = CLIPS[i][1]); seen = {}; top = 0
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
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l) and "NOISE file" not in l][:120]; x["noise"] = {k: sum(k in l for l in L if "NOISE" in l) for k in ("NOISE own", "own is equal", "own differs", "MISMATCH", "hook failed")}
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-15:]
        save(); print(json.dumps(x)[:3000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["disk_free_gb"] = [shutil.disk_usage(tmp).free // 10**9]
        for n, (arm, first, clips) in enumerate([("R", 0, 24)] if a.mode == "truth" else [("M", 0, 12), ("P", 0, 12), ("P", 12, 12), ("M", 12, 12)]):
            serve(n, arm, head, first, clips); r["disk_free_gb"].append(shutil.disk_usage(tmp).free // 10**9)
            if "wrong path" in (r["runs"][-1].get("error") or ""): break
        import hashlib
        r["noise"] = {f.name: hashlib.sha256(torch.load(f, weights_only = True).contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16] for f in sorted(NOISE.glob("*.pt"))}
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
