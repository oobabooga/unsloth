#!/usr/bin/env python3
"""LTX-2.3 distilled GGUF Q4_K_M on Auto, 768x512, 121 frames, 8 steps, on the chip this runs on: is INT8 attention taken, and is a later clip shorter?
M = base checkout, P = head checkout. --mode short: one start that fetches the files and builds the kernels, then M P P M, three clips each; the last two starts add one 1216x704 clip.
--mode clips: R M K P, six prompts each with --seed-add (R = the 16-bit GGUF, K = base with the flash kernel forced). A new server per arm."""
import argparse, glob, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r25p"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--mode", default = "short"); p.add_argument("--clips", type = int, default = 2); p.add_argument("--seed-add", type = int, default = 0)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R25P_LIMIT_MIN", "175")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r25p"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r25p-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PROMPTS = [
    'a fishing boat returning to harbour through morning fog, its engine humming and gulls calling',
    'a jazz trio playing in a dim club, upright bass and brushed drums, close-up on the bassist',
    'a woman in a quiet kitchen looks at the camera and says good morning, then pours coffee',
    'a street drummer playing plastic buckets on a busy city sidewalk, cars passing',
    'an old man playing an acoustic guitar on a porch and singing softly',
    'a dog running across a beach and barking at the waves',
]
KEEP = re.compile(r"gguf_w8a8|int8_attention|diffusion.attention|video\.loaded|parity probe|out of memory|OutOfMemory|load_failed|patch: skipping|offload|compiled dequant|IMPORT_ORDER", re.I)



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


def serve(n, arm, be, clips, big = 0):
    from studio_client import StudioClient
    x = {"n": n, "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{n}_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_DIFFUSION_ROCM_FLASH": "1"} if arm == "K" else {}), **({"UNSLOTH_DIFFUSION_HOST_RAM_CHECK": "0"} if arm == "R" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); x["hip_before_load"] = hip_files(); time.sleep(10); t = time.time(); st = c.video_load("unsloth/LTX-2.3-GGUF", gguf_filename = f"distilled/ltx-2.3-22b-distilled-{'BF16' if arm == 'R' else 'Q4_K_M'}.gguf", memory_mode = "auto", **({"allow_oversized_load": True} if arm == "R" else {}), timeout = 6000, poll = 0.3); x["load_s"] = round(time.time() - t, 1)
        st = c.video_status(); x["hip"] = hip_files(); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_mode", "speed_optims", "transformer_quant", "attention_backend", "gguf_filename")}; print(n, arm, x["load_s"], x["status"], flush = True); save()
        for i in range(clips + big):
            w, h = (1216, 704) if i >= clips else (768, 512)
            if (time.time() - T0) / 60 > LIM: x["error"] = "time"; break
            t = time.time(); c.video_generate(PROMPTS[i], width = w, height = h, num_frames = 121, seed = 1234 + i + a.seed_add); seen = {}; top = 0
            while True:
                q = progress(c); top = max(top, used_mib())
                if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], time.time() - t)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 2400: raise RuntimeError("clip timeout")
                time.sleep(0.25)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            s = round(time.time() - t, 1); ks = sorted(seen); x["clips"].append({"p": i, "size": f"{w}x{h}", "s": s, "used_mib": top, "steps_at": [round(seen[k], 1) for k in ks]}); print(n, arm, i, x["clips"][-1], flush = True); save()
            d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"])
            out.with_name(f"clip_{n}_{arm}_p{i}.mp4").write_bytes(d)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l]
        x["events"] = [l[:520] for l in L if KEEP.search(l)][:60]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-15:]
        save(); print(json.dumps(x)[:3000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "LTX23_MIN_TOKENS" in (d / "core/inference/diffusion_int8_attention_dispatch.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}
        r["disk_free_gb"] = [shutil.disk_usage(tmp).free // 10**9]
        for n, (arm, clips, big) in enumerate([("M", 1, 0), ("M", 3, 0), ("P", 3, 0), ("P", 3, 1), ("M", 3, 1)] if a.mode == "short" else [("R", 6, 0), ("M", 6, 0), ("K", 6, 0), ("P", 6, 0)]):
            serve(n, arm, head if arm == "P" else base, clips, big)
            if arm == "R":  # 42 GB that nothing else reads
                for f in (tmp / "hf").rglob("*BF16.gguf"): os.path.realpath(f) != str(f) and os.unlink(os.path.realpath(f)); f.unlink()
            r["disk_free_gb"].append(shutil.disk_usage(tmp).free // 10**9)
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
