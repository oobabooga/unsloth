#!/usr/bin/env python3
"""LTX-2.3 distilled GGUF Q4_K_M, 768x512, 121 frames, everything on Auto: M = base checkout, P = head checkout. A new server per start, order mirrored.
Per start: seconds of the load and its parts, own RAM at the peak and after, seconds of each clip, SHA-256 of the connectors' outputs, of every denoiser step and of the file."""
import argparse, glob, hashlib, json, os, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r24b"; sys.path.insert(0, str(H)); WIN = os.name == "nt"
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--out", default = "obs_head.json"); p.add_argument("--arms", default = "M2,P2,P2,M2,P1,M1,M1,P1"); p.add_argument("--again", action = "store_true")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R24B_LIMIT_MIN", "100")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24b"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r24b-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PROMPTS = ["A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.",
           "A paper boat drifts down a rain-soaked city gutter at dusk, neon reflections rippling; distant traffic and rain patter."]


def stop(srv):
    try:
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: os.killpg(srv.pid, signal.SIGTERM)
        srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL) if not WIN else srv.kill()
        except Exception: pass


def card_mib():
    t = 0
    for f in glob.glob("/sys/class/drm/card*/device/mem_info_*_used"):
        if f.rsplit("/", 1)[1] in ("mem_info_vram_used", "mem_info_gtt_used"): t += int(open(f).read())
    if not t and not WIN:
        try: t = sum(int(v) for v in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output = True, text = True).stdout.split()) << 20
        except Exception: pass
    return t >> 20


class Watch(threading.Thread):
    """Own RAM (not the mapped files) of the server and its children, and what the PC has free, every 0.1 s."""
    def __init__(self, pid): super().__init__(daemon = True); self.pid, self.on, self.now, self.v = pid, True, 0, {}; self.start()
    def take(self): v, self.v = self.v, {}; return dict(v, private_end = self.now)
    def run(self):
        import psutil
        while self.on:
            try:
                q = psutil.Process(self.pid); n = 0
                for x in (q, *q.children(recursive = True)):
                    try: n += x.memory_info().private >> 20 if WIN else sum(int(l.split()[1]) for l in open(f"/proc/{x.pid}/status") if l.startswith(("RssAnon", "RssShmem"))) >> 10
                    except Exception: pass
                self.now = n; self.v["private_peak"] = max(self.v.get("private_peak", 0), n); self.v["free_min"] = min(self.v.get("free_min", 1 << 30), psutil.virtual_memory().available >> 20)
            except Exception as e: self.v["error"] = repr(e)[:100]
            time.sleep(0.1)


def progress(c):
    end = time.time() + 600
    while True:
        try: return c.video_generate_progress(timeout = 60)
        except Exception:
            if time.time() > end: raise
            time.sleep(2)


def serve(n, arm, clips, be):
    from studio_client import StudioClient
    x = {"n": n, "arm": arm, "want": clips, "clips": []}; r["runs"].append(x); lp = out.with_name(f"server_{n}_{arm}.log")
    if (time.time() - T0) / 60 > LIM: x["error"] = "time"; save(); return
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = os.pathsep.join((str(H / "site"), str(be))), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True})); w = Watch(srv.pid)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(10); w.take(); t = time.time(); x["asked_at"] = round(t, 2)
        c.video_load("unsloth/LTX-2.3-GGUF", gguf_filename = "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf", memory_mode = "auto", timeout = 6000, poll = 0.1); x["load_s"] = round(time.time() - t, 1)
        time.sleep(3); x["load_mem"] = dict(w.take(), card_mib = card_mib()); st = c.video_status(); x["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_optims", "transformer_quant")}; print(n, arm, x["load_s"], x["load_mem"], x["status"], flush = True); save()
        for i in [0, 1][:clips] + ([1] if a.again and clips > 1 else []):
            t = time.time(); c.video_generate(PROMPTS[i], width = 768, height = 512, num_frames = 121, seed = 1234 + i); seen = {}; top = 0
            while True:
                q = progress(c); top = max(top, card_mib())
                if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], time.time() - t)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 3000: raise RuntimeError("clip timeout")
                time.sleep(0.1)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            s = round(time.time() - t, 1); d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"])
            x["clips"].append({"p": i, "s": s, "card_mib": top, "mem": w.take(), "steps_at": [round(seen[k], 1) for k in sorted(seen)], "sha": hashlib.sha256(d).hexdigest()[:16]}); print(n, arm, i, x["clips"][-1], flush = True); save()
            if n < 2: out.with_name(f"clip_{n}_{arm}_p{i}.mp4").write_bytes(d)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:600]
    finally:
        w.on = False; time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; lp.write_text("\n".join(l[:600] for l in L), encoding = "utf-8")
        x["hook"] = [json.loads(l.split("R24B ", 1)[1]) for l in L if "R24B {" in l]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-15:]
        save(); print(json.dumps(x)[:2500], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["cpus"] = os.cpu_count()
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = (Path(a.base).resolve() if a.base else head.parents[1].parent / "base") / "studio" / "backend"
        r["trees"] = {k: "_keep_packed_linears" in (d / "core/inference/video_ltx2.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}
        for n, s in enumerate(a.arms.split(",")): serve(n, s[0], int(s[1]), head if s[0] == "P" else base)
except Exception as e: r["error"] = repr(e)[:800]
save(); print("done", round((time.time() - T0) / 60, 1), "min", r.get("error"))
