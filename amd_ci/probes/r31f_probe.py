#!/usr/bin/env python3
"""Video models on a Windows Ryzen AI PC with 64 GB, everything on Auto. An arm is VIEW + MODEL @GB : CLIPS. Views: M main and P the change on the small PC (the driver's numbers are the small PC's, one program locks
the RAM beyond it, a second one uses the GPU memory beyond the real limit); G main and F the change on the whole machine. Models: g LTX-2.5 GGUF UD-Q4_K_XL, v LTX-2.3 GGUF Q4_K_M. Clips: a, b = prompts; a1, a2 = the same prompt again."""
import argparse, hashlib, json, os, re, secrets, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r31f"; sys.path.insert(0, str(H)); import winmem; E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "Mg@64: Pg@64:")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(E.get("R31F_LIMIT_MIN", "150")); r = {"state": a.state, "arms": a.arms, "runs": []}
tmp = Path(E.get("RUNNER_TEMP") or "/tmp") / "r31f"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r31f-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and not k.startswith("UNSLOTH_")}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); PCS = {}
for gb in (48, 64, 96):  # shared part: Microsoft's formula; the real limit of this PC is about 68,500 MiB for all programs
    ram = gb * 1024 - 820; sh = int(min(0.8 * ram, max(ram - 16384, ram / 2))); PCS[gb] = dict(RAM = ram, FREE = ram - 3500, COMMIT = ram + 1052, SHARED = sh, POOL = int(0.75 * sh) + 512, HOLD = round((68500 - 337 - 0.655 * sh) / 1024))
MODEL = {"g": dict(model_path = "unsloth/LTX-2.5-GGUF", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"), "v": dict(model_path = "unsloth/LTX-2.3-GGUF", gguf_filename = "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf")}
SIZE = {"g": (1280, 704, 121, {}), "v": (768, 512, 121, {})}
KEEP = re.compile(r"moved |ordinary RAM|refused before|ROCm flash|retr|recover|ltx25_te|gpu_peak|prequant|hosted|unified|w8a8|resident|video\.(loaded|memory|vae|load)|out of memory|OutOfMemory|launch failure|load_failed|offload|refus|Traceback|Error|tight|diffusion\.memory", re.I)
ASK = {"a": "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "b": "A steam train crosses a stone bridge over a green valley, white smoke drifting, late afternoon light; the engine chugs and a whistle blows.", "c": "Waves roll onto a black sand beach under a cloudy sky, foam sliding back; the deep sound of surf and distant gulls."}
W = winmem.Counters(tmp / "typeperf.log")


def rows(lines):
    """Two processes write the same file: a line may hold two records, or half of one."""
    o = []; D = json.JSONDecoder()
    for l in lines:
        while l.strip():
            try: v, n = D.raw_decode(l.strip()); l = l.strip()[n:]; o += [v] if isinstance(v, dict) else []
            except ValueError: break
    return o


class Watch(threading.Thread):
    """Lowest free RAM, highest commit, the memory of server and worker, per step."""
    def __init__(self, pid): super().__init__(daemon = True); self.pid, self.on = pid, True; self.v = {}; self.start()
    def run(self):
        import psutil
        q = psutil.Process(self.pid)
        while self.on:
            try:
                m = winmem.mem(); v = self.v; v["min_available"] = min(v.get("min_available", 1 << 30), m[0]); v["commit_max"] = max(v.get("commit_max", 0), m[2]); v["limit_last"] = m[3]
                i = [x.memory_info() for x in (q, *q.children(recursive = True))]; v["max_rss"] = max(v.get("max_rss", 0), sum(x.rss for x in i) >> 20); v["max_private"] = max(v.get("max_private", 0), sum(getattr(x, "private", x.vms) for x in i) >> 20)
            except Exception as e: self.v["watch_error"] = repr(e)[:150]
            time.sleep(0.1)


def beat(x):
    """Seconds since the GPU hold was last used, None without one."""
    f = Path(x["dir"]) / "beat.txt"
    try: return round(time.time() - float(f.read_text().split()[0]), 1) if x.get("held") else None
    except (OSError, ValueError, IndexError): return 9999
def step(x, w, name, call):
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; (Path(x["dir"]) / "clip.txt").write_text(name); w.v = {}
    try: v.update(call(v) or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:1500]
    v["s"] = round(time.time() - t, 1); v["mem"] = dict(w.v); time.sleep(1.5); v["mem"].update(W.between(t, t + v["s"])); v["gpu_hold_beat_s_ago"] = beat(x); v["pid"] = x["pid"]; f0 = Path(x["dir"]) / "mem.jsonl"; L = rows(f0.read_text(encoding = "utf-8").splitlines()) if f0.exists() else []
    f = [l for l in L if l["kind"] == "forward" and l["clip"] == name]; v["steps_s"] = [l.get("s") for l in f]; v["forwards"] = [[l.get("hidden_states"), l.get("audio_hidden_states"), l.get("encoder_hidden_states"), l.get("out")] for l in f]; v["sum_s"] = round(sum(l.get("s", 0) for l in L if l["kind"] == "weights" and l["clip"] == name), 1); v["net_s"] = round(v["s"] - v["sum_s"], 1)
    v["sums"] = {l["at"]: l["sums"] for l in L if l["kind"] == "weights" and l["clip"] == name and "sums" in l}; v["sum_errors"] = [l["error"] for l in L if l["kind"] == "weights" and l["clip"] == name and "error" in l]; v["torch"] = {role: {k: max(l[k] for l in q) for k in ("alloc", "reserved")} for role in ("server", "worker") if (q := [l for l in L if l["kind"] == "torch" and l["clip"] == name and l["role"] == role])}
    print("STEP", x["arm"], name, json.dumps({k: q for k, q in v.items() if k not in ("forwards", "sums")})[:2200], flush = True); save(); return not v.get("error")


def clip(c, x, w, name, v):
    t = time.time(); k = {"start": "s"}.get(name, name[0]); W, HT, N, more = SIZE[x["arm"][1]]; c.video_generate(ASK["c" if name == "stop" else k], width = W, height = HT, num_frames = N, seed = 1234, **more); v["phases"] = {}; asked = False; W8 = []
    while True:
        try: t1 = time.time(); q = c.video_generate_progress(timeout = 120); W8.append(time.time() - t1); v["answers"] = {"n": len(W8), "median": round(sorted(W8)[len(W8) // 2], 3), "p99": round(sorted(W8)[len(W8) * 99 // 100], 3), "max": round(max(W8), 3)}
        except Exception:
            if time.time() - t > 3600: raise
            time.sleep(1); continue
        ph = str(q.get("phase")); v["phases"].setdefault(ph, round(time.time() - t, 1))
        if name == "stop" and ph == "encode" and not asked and time.time() - t > 2.5: asked = True; v["stopped_at"] = round(time.time() - t, 1); v["stop_said"] = str(c.video_cancel())[:300]
        if not q.get("active") and (ph in ("completed", "failed", "cancelled") or q.get("error")): break
        if time.time() - t > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    if name == "stop": return {"end": ph, "said": str(q.get("error"))[:300]}
    if ph != "completed": raise RuntimeError(str(q.get("error")))
    b = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm']}_{name}.mp4").write_bytes(b); v["mp4"] = hashlib.sha256(b).hexdigest()[:16]; v["audio"] = bool(q["video"].get("has_audio", b"mp4a" in b))
    f = Path(x["dir"]) / f"{name}.rgb"; v["frames"] = f.stat().st_size // (W * HT * 3) if f.exists() else 0


def stop(srv): subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60)


def helper(name, d, *args):
    f = open(d / f"{name}.log", "w"); q = subprocess.Popen([sys.executable, "-u", str(H / name), *args], stdout = f, stderr = subprocess.STDOUT, cwd = H, env = env)
    for _ in range(600):
        if "READY" in (d / f"{name}.log").read_text(errors = "replace"): return q
        if q.poll() is not None: break
        time.sleep(1)
    q.kill(); raise RuntimeError(f"{name}: " + (d / f"{name}.log").read_text(errors = "replace")[-600:])


def fetch():
    """The denoiser files before the first arm; the parts Studio picks itself come with the first load."""
    for k in {x[1] for x in a.arms.split()}:
        m = MODEL[k]; t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", m["model_path"], "--allow", m["gguf_filename"], "--limit-min", "50"], env = dict(env, HUBPIN_MIRROR = E.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([m["gguf_filename"], q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()


def serve(spec, trees):
    from studio_client import StudioClient
    arm, _, names = spec.partition(":"); arm, _, gb = arm.partition("@"); small = arm[0] in "MP"; mode = gb.strip("0123456789"); pc = PCS[int(gb.strip("nq") or 64)];  # n = no GPU hold, q = the hold is used only every 20 s
     n = len(r["runs"]); d = tmp / f"d{n}{arm}"; d.mkdir(exist_ok = True); be = trees[arm[0]]; m = MODEL[arm[1]]
    x = {"n": n, "arm": arm, "gb": gb if small else "whole", "dir": str(d), "steps": {}, "at_min": round((time.time() - T0) / 60, 1)}; r["runs"].append(x); lp = d / "server.log"; helpers = []; bs = d / "ballast.jsonl"; srv = w = None
    try:
        if small:
            if mode != "n": helpers.append(helper("gpu_hold.py", d, "--gib", str(pc["HOLD"]), "--beat", str(d / "beat.txt"), "--every", "20" if mode == "q" else "0.2"))
            time.sleep(3); g = (W.rows() or [(0, {})])[-1][1]; x["held"] = 0 if mode == "n" else int((g.get("Shared Usage", 0) + g.get("Dedicated Usage", 0)) / winmem.MIB)
            helpers.append(helper("ballast.py", d, "--free", str(pc["FREE"]), "--commit", "999999", "--state", str(bs)))
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, PYTHONPATH = os.pathsep.join([str(H / "site"), str(be)]), R23V_DIR = str(d), R23V_POOL = str(pc["POOL"] if small else 0), R23V_RAM = str(pc["RAM"] if small else 0), R22V_METER = str(d / "meter.jsonl"), R22V_POOL = str(pc["POOL"] if small else 0), R22V_RAM = str(pc["RAM"] if small else 0), R22V_SHARED = str(pc["SHARED"]), R22V_HELD = str(x.get("held", 0)), **({"GPU_RESOURCE_CACHE_SIZE": str(pc["SHARED"] // 8)} if small and pc["RAM"] > 40000 else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT); x["pid"] = srv.pid; w = Watch(srv.pid); c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(8)
        def load(v): st = c.video_load(**m, memory_mode = "auto", timeout = 6000, poll = 0.5) or {}; return {k: st.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "attention_backend")}
        step(x, w, "plan", lambda v: {k: str(q)[:900] for k, q in c.video_download_plan(m["model_path"], gguf_filename = m["gguf_filename"], memory_mode = "auto").items() if k in ("incompatible_reason", "memory_notice", "required_bytes", "total_bytes")})
        if step(x, w, "load", load):
            for q in filter(None, names.split(",")):
                step(x, w, q, lambda v, q = q: clip(c, x, w, q, v))
                if srv.poll() is not None: break
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if w: w.on = False
        x["server_exit_before_stop"] = srv.poll() if srv else None; x["gpu_hold_alive"] = None if not small or mode == "n" else (beat(x) or 0) < 45 and "HOLDER" not in (d / "gpu_hold.py.log").read_text(errors = "replace"); x["ballast"] = rows(bs.read_text().splitlines()) if bs.exists() else []; x["ram_hold_alive"] = None if not small else len(helpers) >= 1 and helpers[-1].poll() is None and [b.get("event") for b in x["ballast"]][-1:] == ["holding"]
        if srv: time.sleep(1); stop(srv)
        for q in helpers: q.kill(); q.wait()
        f0 = d / "meter.jsonl"; x["meter"] = rows(f0.read_text(encoding = "utf-8").splitlines())[:60] if f0.exists() else []
        L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]; x["events"] = [l[:700] for l in L if KEEP.search(l)][:260]; x["log_tail"] = [l[:400] for l in L][-50:]
        if (d / "mem.jsonl").exists(): out.with_name(f"mem_{n}{arm}.jsonl").write_text((d / "mem.jsonl").read_text(encoding = "utf-8"), encoding = "utf-8")
        for f in d.glob("*.rgb"): f.unlink()
        print("RUN", arm, json.dumps({k: x.get(k) for k in ("error", "held", "gpu_hold_alive", "ram_hold_alive", "server_exit_before_stop")}), flush = True); save(); time.sleep(8)


try:
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"P": head, "F": head, "M": base, "G": base}; r["views"] = PCS
        r["trees"] = {k: "APU_POOL_WINDOWS_VIDEO_ENV" in (t / "core/inference/diffusion_memory.py").read_text(encoding = "utf-8") for k, t in trees.items()}; assert r["trees"] == {"P": True, "F": True, "M": False, "G": False}, r["trees"]
        fetch()
        for spec in a.arms.split(): serve(spec, trees)
        import numpy as np; A = {(x["n"], x["arm"], f.stem[6:]): np.load(f) for x in r["runs"] for f in Path(x["dir"]).glob("first_*.npy")}; r["first"] = {}
        for (n, arm, q), f in A.items():
            for (n2, arm2, q2), g in A.items():
                if n < n2 and arm[1] == arm2[1] and q == q2 and f.shape == g.shape: r["first"][f"{n}{arm} / {n2}{arm2} {q}"] = float(np.linalg.norm((f - g).astype(np.float64)) / np.linalg.norm(g.astype(np.float64)))
        print("FIRST", json.dumps(r["first"]), flush = True)
        r["weights"] = {}
        for x in r["runs"]:
            held, bad = {}, []
            for q, v in x["steps"].items():
                if q == "reload": held = {}
                for at, sums in (v.get("sums") or {}).items():
                    for part, val in sums.items():
                        if held.setdefault(part, val) != val: bad.append([q, at, part])
            r["weights"][f"{x['n']}{x['arm']}"] = {"parts": len(held), "changed": bad}
        r["same_latents"] = {}
        for x in r["runs"]:
            for y in r["runs"]:
                if x["n"] < y["n"] and x["arm"][1] == y["arm"][1]:
                    for q in set(x["steps"]) & set(y["steps"]):
                        A, B = x["steps"][q].get("forwards"), y["steps"][q].get("forwards")
                        if A and B: r["same_latents"][f"{x['n']}{x['arm']} / {y['n']}{y['arm']} {q}"] = A == B or next((i for i, (g, h) in enumerate(zip(A, B)) if g != h), "length")
        print("WEIGHTS", json.dumps(r["weights"])); print("LATENTS", json.dumps(r["same_latents"]), flush = True)
except Exception as e: r["error"] = repr(e)[:800]
W.stop(); r["min"] = round((time.time() - T0) / 60, 1); save(); print("R31F_DONE", r["min"], "min", r.get("error"), flush = True)
