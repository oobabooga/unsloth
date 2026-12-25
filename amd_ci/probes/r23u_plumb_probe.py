#!/usr/bin/env python3
"""LTX-2.5 with sound, 1280x704, 121 frames, everything on Auto, on a Ryzen AI Max PC held to less memory. An arm is TREE + VIEW + MODEL: M main, P the change; s = a PC with 64 GB (its GPU
may use 31,948 MiB, 1,000 of it are the desktop's), t = the same with 2,800 for the desktop, b = a busy PC with 128 GB (63,900 MiB, 47,100 free), f = the machine as it is; g = the default GGUF, l = the same with a LoRA, a = the full model on Auto."""
import argparse, base64, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r22s"; sys.path.insert(0, str(HERE)); E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--arms", default = "Pfg: Nfg: Pfg: Pfg: Nfg: Nfg: Pfg: Nfg:a1 Pfg:a1")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(E.get("R22S_LIMIT_MIN", "160")); r = {"state": a.state, "runs": []}
tmp = Path(E.get("RUNNER_TEMP") or E.get("R22S_TMP") or "/tmp") / "r22s"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22s-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
VIEW = {"s": (31948, 63900, 1000), "t": (31948, 63900, 2800), "b": (102400, 127900, 16800), "f": (0, 0, 0)}
MODEL = {"g": dict(model_path = "unsloth/LTX-2.5-GGUF", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"), "a": dict(model_path = "Lightricks/LTX-2.5-Diffusers")}
MODEL["z"] = dict(model_path = "Tongyi-MAI/Z-Image-Turbo", transformer_quant = "none", image = True); MODEL["i"] = dict(model_path = "Tongyi-MAI/Z-Image-Turbo", image = True)
MODEL["l"] = dict(MODEL["g"], loras = [{"id": "EllaPriest45/LTX2.5_styles:3D Animation Style - LTX2.5 - 3dsrx,txttovideo 0.8str,imagetovideo 0.4str.safetensors", "weight": 0.8}])
if E.get("R22S_DRY"): MODEL = {k: json.loads(E["R22S_DRY"]) for k in MODEL}
W, HT, N = (64, 64, 9) if E.get("R22S_DRY") else (1280, 704, 121)
KEEP = re.compile(r"moved |rocm_triton|vae_prebuild|ROCm flash|retr|recover|ltx25_te|gpu_peak|prequant|native_hosted|unified|w8a8|video\.(loaded|memory|vae|load)|out of memory|OutOfMemory|load_failed|offload|resident|refus|Traceback|Error|tight", re.I)
PIC = base64.b64encode((HERE / "start.png").read_bytes()).decode()
ASK = {"a": "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "b": "A steam train crosses a stone bridge over a green valley, white smoke drifting, late afternoon light; the engine chugs and a whistle blows.",
       "s": "The cat turns its head slowly towards the window and blinks, its whiskers move, soft daylight; a quiet room and faint birdsong.", "c": "Waves roll onto a black sand beach under a cloudy sky, foam sliding back; the deep sound of surf and distant gulls.", "d": "A potter shapes a clay bowl on a spinning wheel in a sunny workshop; the wheel hums and wet clay squeaks."}


class Watch(threading.Thread):
    """Per clip and phase: least memory left in the GPU's pool, least available RAM, swap, the memory of server and worker."""
    def __init__(self, pid):
        super().__init__(daemon = True); self.pid, self.on, self.v, self.label = pid, True, {}, ("start", "start"); self.by = {}; self.S = next((f.parent for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")), None); self.first = self.vm(); self.start()
    vm = staticmethod(lambda: {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout", "oom_kill "))})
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
                for k, x in (("pool_left", left), ("available", d["MemAvailable"]), ("free", d["MemFree"])): v[k] = min(v.get(k, 1 << 30), x)
                for k, x in q.items(): v["max_" + k] = max(v.get("max_" + k, 0), x)
                for k in s: v[k] = s[k] - self.first[k]
            except Exception as e: self.v["watch_error"] = repr(e)[:150]
            time.sleep(0.1)


def step(x, w, name, call):
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; (Path(x["dir"]) / "clip.txt").write_text(name); w.label = (name, "all")
    try: v.update(call(v) or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:1200]
    v["s"] = round(time.time() - t, 1); w.label = ("idle", "after " + name); v["mem"] = json.loads(json.dumps(w.v.get(name) or {})); L = [json.loads(l) for l in (Path(x["dir"]) / "mem.jsonl").read_text().splitlines()]
    f = [l for l in L if l["kind"] == "forward" and l["clip"] == name]; v["steps_s"] = [l.get("s") for l in f]; v["forwards"] = [[l.get("hidden_states"), l.get("audio_hidden_states"), l.get("encoder_hidden_states")] for l in f]
    v["torch"] = {role: {k: max(l[k] for l in q) for k in ("alloc", "reserved")} for role in ("server", "worker") if (q := [l for l in L if l["kind"] == "torch" and l["clip"] == name and l["role"] == role])}; time.sleep(1.5)
    print("STEP", x["arm"], name, json.dumps({k: q for k, q in v.items() if k != "forwards"})[:2500], flush = True); save()


def clip(c, x, w, name, v):
    t = time.time(); k = {"start": "s"}.get(name, name[0]); c.video_generate(ASK["c" if name == "stop" else k], width = W, height = HT, num_frames = N, seed = 1234, **({"first_frame": PIC} if name == "start" else {})); v["phases"] = {}; asked = False
    while True:
        try: q = c.video_generate_progress(timeout = 120)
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


def compare(f, g):
    import numpy as np
    A, B = (np.memmap(q, np.uint8, "r") for q in (f, g)); n = W * HT * 3; top = over = 0; sq = tot = 0.0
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


def kids(pid):
    """What the server's children got from it."""
    o = {}; todo = [pid]
    while todo:
        i = todo.pop()
        try:
            for t in os.listdir(f"/proc/{i}/task"): todo += map(int, open(f"/proc/{i}/task/{t}/children").read().split())
            if i != pid: o[i] = [open(f"/proc/{i}/cmdline").read().replace("\0", " ")[-90:], [q for q in open(f"/proc/{i}/environ").read().split("\0") if q.startswith("GPU_PINNED")]]
        except OSError: pass
    return o


COPY = """
import os, sys
import unsloth
import torch
print("ENV", os.environ.get("GPU_PINNED_MIN_XFER_SIZE"), unsloth.__file__, flush = True)
x = torch.randint(0, 256, (64 << 20,), dtype = torch.uint8); y = x.cuda(); torch.cuda.synchronize(); z = y.cpu(); print("SAME", bool(torch.equal(x, z)), torch.version.hip, flush = True)
"""


def imported(head):
    for keep in ("", "1", "", "1"):
        e = dict(env, PYTHONPATH = str(head.parents[1]), AMD_LOG_LEVEL = "5", **({"UNSLOTH_ROCM_PIN_COPIES": keep} if keep else {})); q = subprocess.run([sys.executable, "-c", COPY], env = e, capture_output = True, text = True, errors = "replace", timeout = 900); L = q.stdout + q.stderr
        r.setdefault("import_unsloth", []).append({"keep_pinning": keep, "rc": q.returncode, "pinned_copies": L.count("Copy Using Pinned"), "staged_copies": L.count("Copy Using Staging"), "said": [l for l in q.stdout.splitlines() if l.startswith(("ENV", "SAME"))], "tail": q.stderr[-500:] if q.returncode else ""}); print("IMPORT", json.dumps(r["import_unsloth"][-1]), flush = True); save()


def serve(arm, tree, names):
    from studio_client import StudioClient
    n = len(r["runs"]); d = tmp / f"d{n}{arm}"; d.mkdir(exist_ok = True); (d / "mem.jsonl").write_text(""); x = {"n": n, "arm": arm, "dir": str(d), "at_min": round((time.time() - T0) / 60, 1), "steps": {}}; r["runs"].append(x); lp = tmp / f"server_{n}{arm}.log"; bs = d / "ballast.jsonl"; bal = srv = w = None
    pool, ram, desk = VIEW[arm[1]]; m = MODEL[arm[2]]
    try:
        if pool and not E.get("R22S_DRY"):
            bal = subprocess.Popen([sys.executable, str(HERE / "gpu_ballast.py"), "--left", str(pool - desk), "--state", str(bs)], stdout = subprocess.PIPE, text = True)
            if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast")
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, PYTHONPATH = os.pathsep.join([str(HERE / "site"), str(tree), str(tree.parents[1]), *filter(None, [E.get("R22S_PYDEPS")])]), R22S_DIR = str(d), TRITON_CACHE_DIR = str(d / "triton"), MIOPEN_USER_DB_PATH = str(d / "miopen"), MIOPEN_CUSTOM_CACHE_DIR = str(d / "miopen"), **({"UNSLOTH_ROCM_PIN_COPIES": "1"} if arm[0] == "N" else {}), R22S_POOL = str(63900 if arm[1] == "b" else pool), R22S_HIDE = str(38500 if arm[1] == "b" else 0), R22S_CAP = str(45500 if arm[1] == "b" else 0), R22S_RAM = str(ram), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(5)
        def load(v):
            if m.get("image"):
                c.images_load(**{k: q for k, q in m.items() if k != "image"}, timeout = 6000, poll = 0.5); st = c.images_status() or {}; return {k: str(st.get(k))[:120] for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy")}
            st = c.video_load(**m, memory_mode = "auto", timeout = 6000, poll = 0.5) or {}; return {k: st.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "attention_backend")}
        x["disk_before"] = du(); m.get("image") or step(x, w, "plan", lambda v: {k: str(q)[:900] for k, q in c.video_download_plan(m["model_path"], **{k: q for k, q in m.items() if k != "model_path"}, memory_mode = "auto").items() if k in ("incompatible_reason", "memory_notice", "required_bytes", "total_bytes", "download_bytes")})
        step(x, w, "load", load); x["disk_after"] = du(); x["children"] = kids(srv.pid); x["said"] = [l for l in lp.read_text(errors = "replace").splitlines() if "GPU_PINNED_MIN_XFER_SIZE" in l][:3]
        if x["steps"]["load"].get("error"): return
        for q in names: step(x, w, q, (lambda v: (c.video_unload(), load(v))[1]) if q == "reload" else (lambda v, q = q: clip(c, x, w, q, v)))
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if w: w.on = False
        if srv: x["server_exit_before_stop"] = srv.poll(); time.sleep(1); stop(srv)
        if bal: bal.kill(); bal.wait()
        x["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()] if bs.exists() else []; x["watch"] = w.v if w else None; x["anon_by_pid"] = w.by if w else None
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["events"] = [l[:600] for l in L if KEEP.search(l)][:260]; x["hooks"] = [l for l in map(json.loads, (d / "mem.jsonl").read_text().splitlines()) if l["kind"] not in ("torch", "forward")]; out.with_name(f"mem_{n}{arm}.jsonl").write_text((d / "mem.jsonl").read_text())
        print("RUN", arm, x.get("error"), json.dumps(x["ballast"]), json.dumps(x["hooks"])[:900], flush = True); print(*x["events"][:60], sep = "\n", flush = True)
        if x.get("error") or any(s.get("error") for s in x["steps"].values()): x["log_tail"] = [l[:400] for l in L][-40:]; print(*x["log_tail"], sep = "\n", flush = True)
        save(); time.sleep(6)


try:
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; trees = {"P": head, "N": head}; r["meminfo"] = open("/proc/meminfo").read().splitlines()[:3]
        assert (head.parents[1] / "unsloth/_rocm_shared_ram_copies.py").is_file(); imported(head)
        for spec in a.arms.split(): arm, _, names = spec.partition(":"); serve(arm, trees[arm[0]], [q for q in names.split(",") if q])
        F = {(x["n"], x["arm"], f.stem): f for x in r["runs"] for f in Path(x["dir"]).glob("*.rgb") if f.stem != "stop"}; r["compare"] = {}
        for (n, arm, q), f in F.items():
            for (n2, arm2, q2), g in F.items():
                if (n, q) < (n2, q2) and arm[2] == arm2[2] and (q == q2 or {q, q2} == {"a1", "a2"}): r["compare"][f"{n}{arm} {q} / {n2}{arm2} {q2}"] = compare(f, g); print("COMPARE", n, arm, q, n2, arm2, q2, r["compare"][f"{n}{arm} {q} / {n2}{arm2} {q2}"], flush = True); save()
        import numpy as np; A = {(x["n"], x["arm"], f.stem[6:]): np.load(f) for x in r["runs"] for f in Path(x["dir"]).glob("first_*.npy")}; r["first"] = {}
        for (n, arm, q), f in A.items():
            for (n2, arm2, q2), g in A.items():
                if n < n2 and arm[2] == arm2[2] and q == q2 and f.shape == g.shape: r["first"][f"{n}{arm} / {n2}{arm2} {q}"] = float(np.linalg.norm((f - g).astype(np.float64)) / np.linalg.norm(g.astype(np.float64)))
        print("FIRST", json.dumps(r["first"]), flush = True)
        for f in F.values(): f.unlink()
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R22S_DONE", r["min"], "min", r.get("error"), flush = True)
