#!/usr/bin/env python3
"""Video models on a Ryzen AI PC under Linux that is held to less memory, everything on Auto. An arm is TREE + VIEW + MODEL: M main, P the change, Q the change with a trial that keeps blocks on the GPU;
s = a PC with 64 GB (its GPU may use 31,948 MiB, 1,000 of it are the desktop's), q = one with 32 GB, f = the machine as it is;
g = LTX-2.5 GGUF (36 GB to download), v = LTX-2.3 GGUF (30 GB), w = Wan 2.2 5B GGUF, l = g with a LoRA; view t = s with 2,800 MiB for the desktop"""
import argparse, base64, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r27pc"; sys.path.insert(0, str(HERE)); E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--arms", default = "Pqg: Msg: Psg:a1,b Pfg:a1,b"); p.add_argument("--env", default = "", help = "K=V,... for the server of every arm (the protection against damaged copies)")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(E.get("R23V_LIMIT_MIN", "130")); r = {"state": a.state, "runs": []}
tmp = Path(E.get("RUNNER_TEMP") or E.get("R23V_TMP") or "/tmp") / "r23v"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r23v-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
import hubpin
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
VIEW = {"s": (31948, 63900, 1000), "t": (31948, 63900, 2800), "u": (31948, 63900, 6500), "z": (31948, 63900, 300), "e": (23900, 47900, 2000), "q": (15974, 31900, 1000), "f": (0, 0, 0)}; env.update(q.split("=", 1) for q in a.env.split(",") if q); r["env"] = a.env
WAIT = {k[-1]: float(v) for k, v in env.items() if k.startswith("R23V_WAIT_")}   # seconds from the load to the first clip, per tree
MODEL = {"g": dict(model_path = "unsloth/LTX-2.5-GGUF", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"), "v": dict(model_path = "unsloth/LTX-2.3-GGUF", gguf_filename = "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf"),
         "w": dict(model_path = "unsloth/Wan2.2-TI2V-5B-GGUF", gguf_filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf")}
MODEL["l"] = dict(MODEL["g"], loras = [{"id": "EllaPriest45/LTX2.5_styles:3D Animation Style - LTX2.5 - 3dsrx,txttovideo 0.8str,imagetovideo 0.4str.safetensors", "weight": 0.8}])
SIZE = {"l": (1280, 704, 121, {}), "g": (1280, 704, 121, {}), "v": (768, 512, 121, {}), "w": (1280, 704, 33, {"steps": 12})}
WAY = {"Pz": "staged", "Mz": "staged", "Ps": "staged", "Ms": "staged", "Pt": "connectors", "Pu": "connectors", "Pe": "connectors"}; MODEL["q"] = dict(MODEL["g"], gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf"); SIZE["q"] = SIZE["g"]
MODEL.update(n = MODEL["g"], x = MODEL["g"]); SIZE.update(n = (1280, 704, 241, {}), x = (1280, 704, 361, {}))   # longer clips
if E.get("R23V_DRY"): MODEL = {k: json.loads(E["R23V_DRY"]) for k in MODEL}
if E.get("R23V_DRY"): SIZE = {k: (768, 512, 9, {}) for k in SIZE}
KEEP = re.compile(r"moved |ordinary RAM|connectors|Killed|refused before|vram_floor|rocm_triton|vae_prebuild|ROCm flash|retr|recover|ltx25_te|gpu_peak|prequant|native_hosted|unified|w8a8|safetensors reader|mapped host weights|dit_resident|video\.(loaded|memory|vae|load)|out of memory|OutOfMemory|load_failed|offload|resident|refus|Traceback|Error|tight", re.I)
PIC = base64.b64encode((HERE / "start.png").read_bytes()).decode()
ASK = {"a": "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "b": "A steam train crosses a stone bridge over a green valley, white smoke drifting, late afternoon light; the engine chugs and a whistle blows.",
       "s": "The cat turns its head slowly towards the window and blinks, its whiskers move, soft daylight; a quiet room and faint birdsong.", "c": "Waves roll onto a black sand beach under a cloudy sky, foam sliding back; the deep sound of surf and distant gulls.", "d": "A potter shapes a clay bowl on a spinning wheel in a sunny workshop; the wheel hums and wet clay squeaks."}


class Watch(threading.Thread):
    """Per clip and phase: least memory left in the GPU's pool, least available RAM, swap, the memory of server and worker."""
    def __init__(self, pid, other = None):
        super().__init__(daemon = True); self.other = other; self.pid, self.on, self.v, self.label = pid, True, {}, ("start", "start"); self.by = {}; self.S = next((f.parent for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")), None); self.first = self.vm(); self.start()
    vm = staticmethod(lambda: {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout", "oom_kill "))})
    def point(self, v, d, left):
        """Who holds the memory at the lowest point: private RAM + swap of every process of Studio, and the kernel's own counters."""
        P, todo = {}, [self.pid]
        while todo:
            i = todo.pop()
            try:
                for t in os.listdir(f"/proc/{i}/task"): todo += map(int, open(f"/proc/{i}/task/{t}/children").read().split())
                s = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open(f"/proc/{i}/status") if l.startswith(("RssAnon", "VmSwap", "VmLck", "VmPin"))}
                if s and s["RssAnon"] + s["VmSwap"] > 100: P[i] = [s["RssAnon"], s["VmSwap"], s["VmLck"], s["VmPin"]]
            except (OSError, KeyError): pass
        v["low_point"] = {"t": round(time.time(), 2), "available": d["MemAvailable"], "pool_left": left, "private": sum(q[0] + q[1] for q in P.values()), "pids": P, **{k: d.get(k) for k in ("MemFree", "Cached", "AnonPages", "Shmem", "Mapped", "Mlocked", "Unevictable", "SReclaimable", "SUnreclaim")}, "swap": d["SwapTotal"] - d["SwapFree"]}
    def tree(self):
        q, todo = {"anon": 0, "file": 0, "shmem": 0, "swap": 0}, [self.pid]; by = {}
        while todo:
            i = todo.pop()
            try:
                for t in os.listdir(f"/proc/{i}/task"): todo += map(int, open(f"/proc/{i}/task/{t}/children").read().split())
                for l in open(f"/proc/{i}/status"):
                    for k, n in (("RssAnon", "anon"), ("RssFile", "file"), ("RssShmem", "shmem"), ("VmSwap", "swap")):
                        if l.startswith(k): q[n] += int(l.split()[1]) >> 10; by[i] = by.get(i, 0) + ((int(l.split()[1]) >> 10) if n == "anon" else 0)
            except OSError: pass
        if self.label[0] not in self.by or q["anon"] > self.by[self.label[0]][0]: self.by[self.label[0]] = [q["anon"], {k: x for k, x in by.items() if x > 300}]
        return q
    def run(self):
        n = 0; q = {}
        while self.on:
            try:
                d = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}; v = self.v.setdefault(self.label[0], {}).setdefault(self.label[1], {}); s = self.vm()
                left = (int((self.S / "mem_info_gtt_total").read_text()) - int((self.S / "mem_info_gtt_used").read_text())) >> 20 if self.S else 0
                if n % 5 == 0: q = self.tree()
                n += 1
                if d["MemAvailable"] < v.get("available", 1 << 30) - 8: self.point(v, d, left)
                for k, x in (("pool_left", left), ("available", d["MemAvailable"]), ("free", d["MemFree"])): v[k] = min(v.get(k, 1 << 30), x)
                for k, x in q.items(): v["max_" + k] = max(v.get("max_" + k, 0), x)
                for k in s: v[k] = s[k] - self.first[k]
                v["max_swap_used"] = max(v.get("max_swap_used", 0), d["SwapTotal"] - d["SwapFree"])
                if self.other and n % 5 == 1: v["max_swap_ballast"] = max(v.get("max_swap_ballast", 0), next((int(l.split()[1]) >> 10 for l in open(f"/proc/{self.other}/status") if l.startswith("VmSwap")), 0))
            except Exception as e: self.v["watch_error"] = repr(e)[:150]
            time.sleep(0.1)


def step(x, w, name, call):
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; (Path(x["dir"]) / "clip.txt").write_text(name); w.label = (name, "all")
    try: v.update(call(v) or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:1200]
    v["s"] = round(time.time() - t, 1); w.label = ("idle", "after " + name); v["mem"] = json.loads(json.dumps(w.v.get(name) or {})); L = [json.loads(l) for l in (Path(x["dir"]) / "mem.jsonl").read_text().splitlines()]
    f = [l for l in L if l["kind"] == "forward" and l["clip"] == name]; v["steps_s"] = [l.get("s") for l in f]; v["free_after_step"] = [l.get("free") for l in f]; v["forwards"] = [[l.get("hidden_states"), l.get("audio_hidden_states"), l.get("encoder_hidden_states"), l.get("out")] for l in f]
    v["sum_s"] = round(sum(l.get("s", 0) for l in L if l["kind"] == "weights" and l["clip"] == name), 1); v["net_s"] = round(v["s"] - v["sum_s"], 1); v["conv"] = next((l["counts"] for l in L if l["kind"] == "conv" and l["clip"] == name), None)
    v["sums"] = {l["at"]: l["sums"] for l in L if l["kind"] == "weights" and l["clip"] == name and "sums" in l}; v["sum_errors"] = [l["error"] for l in L if l["kind"] == "weights" and l["clip"] == name and "error" in l]; v["torch"] = {role: {k: max(l[k] for l in q) for k in ("alloc", "reserved")} for role in ("server", "worker") if (q := [l for l in L if l["kind"] == "torch" and l["clip"] == name and l["role"] == role])}; time.sleep(WAIT.get(x["arm"][0], 1.5) if name == "load" else 1.5)
    print("STEP", x["arm"], name, json.dumps({k: q for k, q in v.items() if k != "forwards"})[:2500], flush = True); save()


def clip(c, x, w, name, v):
    t = time.time(); k = {"start": "s"}.get(name, name[0]); W, HT, N, more = SIZE[x["arm"][2]]; c.video_generate(ASK["c" if name == "stop" else k], width = W, height = HT, num_frames = N, seed = 1234, **more, **({"first_frame": PIC} if name == "start" else {})); v["phases"] = {}; asked = False; W8 = []
    while True:
        try: t1 = time.time(); q = c.video_generate_progress(timeout = 120); W8.append(time.time() - t1); v["answers"] = {"n": len(W8), "median": round(sorted(W8)[len(W8) // 2], 3), "p99": round(sorted(W8)[len(W8) * 99 // 100], 3), "max": round(max(W8), 3)}
        except Exception:
            if time.time() - t > 3600: raise
            time.sleep(1); continue
        ph = str(q.get("phase")); w.label = (name, ph); v["phases"].setdefault(ph, round(time.time() - t, 1))
        if name == "stop" and ph == "encode" and not asked and time.time() - t > 2.5: asked = True; v["stopped_at"] = round(time.time() - t, 1); v["stop_said"] = str(c.video_cancel())[:300]
        if not q.get("active") and (ph in ("completed", "failed", "cancelled") or q.get("error")): break
        if time.time() - t > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    if name == "stop": return {"end": ph, "said": str(q.get("error"))[:300]}
    if ph != "completed": raise RuntimeError(str(q.get("error")))
    b = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm']}_{name}.mp4").write_bytes(b); v["mp4"] = hashlib.sha256(b).hexdigest()[:16]; v["audio"] = bool(q["video"].get("has_audio", b"mp4a" in b))
    f = Path(x["dir"]) / f"{name}.rgb"; v["frames"] = f.stat().st_size // (W * HT * 3) if f.exists() else 0


def compare(f, g, m):
    import numpy as np
    A, B = (np.memmap(q, np.uint8, "r") for q in (f, g)); n = SIZE[m][0] * SIZE[m][1] * 3; top = over = 0; sq = tot = 0.0
    if A.size != B.size: return {"size": [A.size, B.size]}
    for i in range(0, A.size, n): q = np.abs(A[i:i + n].astype(np.int16) - B[i:i + n]).astype(np.int32); top = max(top, int(q.max())); over += int((q > 2).sum()); tot += float(q.sum()); sq += float((q * q).sum())
    return {"max": top, "mean": round(tot / A.size, 4), "over_2": round(over / A.size, 6), "psnr": round(float(10 * np.log10(65025 / (sq / A.size))), 1) if sq else "equal"}


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(60); return
        except Exception: pass


def du():
    n = {}
    for f in (tmp / "hf").rglob("*"):
        if f.is_file() and not f.is_symlink(): k = next((q for q in f.parts if q.startswith("models--")), "other"); n[k] = n.get(k, 0) + f.stat().st_size
    return {k: round(v / 1e9, 2) for k, v in n.items() if v > 5e7}


def cached(f):
    """Share of a file that lies in the page cache."""
    import ctypes, mmap
    n = f.stat().st_size; pages = (n + 4095) // 4096; v = (ctypes.c_ubyte * pages)(); C = ctypes.CDLL(None, use_errno = True); C.mmap.restype = ctypes.c_void_p; C.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    with open(f, "rb") as h: at = C.mmap(None, n, 1, 1, h.fileno(), 0)
    C.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]; C.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; rc = C.mincore(at, n, v); C.munmap(at, n)
    return -1 if rc else sum(q & 1 for q in bytes(v)) * 4096


def page_cache(cold, gguf):
    """All model files of this arm out of the page cache, or all in it, right before the server starts."""
    t = time.time(); F = [f for f in (tmp / "hf").rglob("*") if f.is_file() and not f.is_symlink() and f.stat().st_size > 8 << 20]; other = {os.path.realpath(f) for f in (tmp / "hf").rglob("*.gguf") if f.name != Path(gguf).name}; F = [f for f in F if str(f.resolve()) not in other]
    for f in F:
        with open(f, "rb", buffering = 0) as h:
            if cold: os.fdatasync(h.fileno()); os.posix_fadvise(h.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            else:
                b = bytearray(16 << 20)
                while h.readinto(b): pass
    have = sum(cached(f) for f in F); size = sum(f.stat().st_size for f in F); return {"cold": cold, "files_gib": round(size / 2**30, 2), "cached_gib": round(have / 2**30, 2), "s": round(time.time() - t, 1)}


def serve(arm, tree, names):
    from studio_client import StudioClient
    n = len(r["runs"]); d = tmp / f"d{n}{arm}"; d.mkdir(exist_ok = True); (d / "mem.jsonl").write_text(""); x = {"n": n, "arm": arm, "dir": str(d), "at_min": round((time.time() - T0) / 60, 1), "steps": {}}; r["runs"].append(x); lp = tmp / f"server_{n}{arm}.log"; bs = d / "ballast.jsonl"; bal = srv = w = None
    pool, ram, desk = VIEW[arm[1]]; m = MODEL[arm[2]]
    try:
        if pool and not E.get("R23V_DRY"):
            bal = subprocess.Popen([sys.executable, str(HERE / "gpu_ballast.py"), "--left", str(pool - desk), "--state", str(bs)], stdout = subprocess.PIPE, text = True)
            if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast")
        x["warm_up"] = "warmup" in names
        if n: x["page_cache"] = page_cache("cold" in names, m.get("gguf_filename") or "none"); print("CACHE", arm, x["page_cache"], flush = True)
        names = [q for q in names if q not in ("cold", "warmup")]
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, HF_ENDPOINT = hubpin.start() if n == 0 or (m.get("gguf_filename") or "") not in {MODEL[y["arm"][2]].get("gguf_filename") for y in r["runs"][:-1]} else hubpin.HUB, HF_HUB_DISABLE_XET = "1", PYTHONPATH = os.pathsep.join([str(HERE / "site"), str(tree), *filter(None, [E.get("R23V_PYDEPS")])]), R23V_DIR = str(d), TRITON_CACHE_DIR = str(d / "triton"), MIOPEN_USER_DB_PATH = str(d / "miopen"), MIOPEN_CUSTOM_CACHE_DIR = str(d / "miopen"), R23V_POOL = str(pool), R23V_RAM = str(ram), **({"R23V_RESIDENT": "1"} if arm[0] == "Q" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        x["env"] = {k: v for k, v in e.items() if k in dict(q.split("=", 1) for q in a.env.split(",") if q)}
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid, bal.pid if bal else None)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(5)
        def load(v):
            st = c.video_load(**m, memory_mode = "auto", timeout = 6000, poll = 0.5) or {}; return {k: st.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "attention_backend")}
        x["disk_before"] = du(); step(x, w, "plan", lambda v: {k: str(q)[:900] for k, q in c.video_download_plan(m["model_path"], **{k: q for k, q in m.items() if k not in ("model_path", "loras")}, memory_mode = "auto").items() if k in ("incompatible_reason", "memory_notice", "required_bytes", "total_bytes", "download_bytes")})
        step(x, w, "load", load); x["disk_after"] = du()
        if x["steps"]["load"].get("error"): return
        for q in names: step(x, w, q, (lambda v: (c.video_unload(), load(v))[1]) if q == "reload" else (lambda v, q = q: clip(c, x, w, q, v)))
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if w: w.on = False
        if srv: x["server_exit_before_stop"] = srv.poll(); time.sleep(1); stop(srv)
        if bal: bal.kill(); bal.wait()
        x["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()] if bs.exists() else []; x["watch"] = w.v if w else None; x["anon_by_pid"] = w.by if w else None
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["events"] = [l[:600] for l in L if KEEP.search(l)][:260]; x["hooks"] = [l for l in map(json.loads, (d / "mem.jsonl").read_text().splitlines()) if l["kind"] not in ("torch", "forward")]; x["connectors"] = [l for l in x["hooks"] if l["kind"] == "connectors"]; x["disk_fetched_gb"] = None if n == 0 or (m.get("gguf_filename") or "") not in {MODEL[y["arm"][2]].get("gguf_filename") for y in r["runs"][:-1]} else {k: round(v - x.get("disk_before", {}).get(k, 0), 2) for k, v in du().items() if v - x.get("disk_before", {}).get(k, 0) > 0.01}; out.with_name(f"mem_{n}{arm}.jsonl").write_text((d / "mem.jsonl").read_text())
        print("RUN", arm, x.get("error"), json.dumps(x["ballast"]), json.dumps(x["hooks"])[:900], flush = True); print(*x["events"][:60], sep = "\n", flush = True)
        if x.get("error") or any(s.get("error") for s in x["steps"].values()): x["log_tail"] = [l[:400] for l in L][-40:]; print(*x["log_tail"], sep = "\n", flush = True)
        save(); time.sleep(6)


try:
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; trees = {"P": head, "Q": head, "M": head.parents[1].parent / "base" / "studio" / "backend"}; r["meminfo"] = open("/proc/meminfo").read().splitlines()[:3]
        r["trees"] = {k: "def _open_read_ahead(" in (t / "core/inference/video_ltx25_te_worker.py").read_text(encoding = "utf-8") for k, t in trees.items()}; assert E.get("R23V_DRY") or r["trees"] == {"P": True, "Q": True, "M": False}, r["trees"]
        for spec in a.arms.split():
            arm, _, names = spec.partition(":"); serve(arm, trees[arm[0]], [q for q in names.split(",") if q]); x = r["runs"][-1]; e = " ".join(x.get("events") or [])
            x["way"] = "connectors" if "text connectors stay on their file view" in e else "staged" if "the encoder streams from its file" in e else "streamed" if "ordinary RAM and stream" in e else "neither"; print("WAY", arm, x["way"], flush = True)
            wrong = x.get("error") or next((f"{k}: {v['error'][:200]}" for k, v in x["steps"].items() if v.get("error")), None) or (None if E.get("R23V_DRY") or arm[1] == "f" or x["way"] == (WAY.get(arm[:2], "streamed")) else "way " + x["way"])
            if wrong: raise RuntimeError(f"stopped early, {arm}: {wrong}")   # the other arms would prove nothing
        F = {(x["n"], x["arm"], f.stem): f for x in r["runs"] for f in Path(x["dir"]).glob("*.rgb") if f.stem != "stop"}; r["compare"] = {}
        for (n, arm, q), f in F.items():
            for (n2, arm2, q2), g in F.items():
                if (n, q) < (n2, q2) and arm[2] == arm2[2] and (q == q2 or {q, q2} == {"a1", "a2"}): r["compare"][f"{n}{arm} {q} / {n2}{arm2} {q2}"] = compare(f, g, arm[2]); print("COMPARE", n, arm, q, n2, arm2, q2, r["compare"][f"{n}{arm} {q} / {n2}{arm2} {q2}"], flush = True); save()
        import numpy as np; A = {(x["n"], x["arm"], f.stem[6:]): np.load(f) for x in r["runs"] for f in Path(x["dir"]).glob("first_*.npy")}; r["first"] = {}
        for (n, arm, q), f in A.items():
            for (n2, arm2, q2), g in A.items():
                if n < n2 and arm[2] == arm2[2] and q == q2 and f.shape == g.shape: r["first"][f"{n}{arm} / {n2}{arm2} {q}"] = float(np.linalg.norm((f - g).astype(np.float64)) / np.linalg.norm(g.astype(np.float64)))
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
                if x["n"] < y["n"] and x["arm"][2] == y["arm"][2]:
                    for q in set(x["steps"]) & set(y["steps"]):
                        A, B = x["steps"][q].get("forwards"), y["steps"][q].get("forwards")
                        if A and B: r["same_latents"][f"{x['n']}{x['arm']} / {y['n']}{y['arm']} {q}"] = A == B or next((i for i, (g, h) in enumerate(zip(A, B)) if g != h), "length")
        print("WEIGHTS", json.dumps(r["weights"])); print("LATENTS", json.dumps(r["same_latents"]), flush = True)
        for f in F.values(): f.unlink()
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R23V_DONE", r["min"], "min", r.get("error"), flush = True)
