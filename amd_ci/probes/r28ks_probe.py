#!/usr/bin/env python3
"""Radeon 8060S: MiniMax-H3 GGUF clips through Studio, on the whole machine and as a PC with 32 GB of RAM. --plan MODEL:ARM:CLIP+CLIP,... ARM: ref, main (today, small PC), patch (small PC)."""
import argparse, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r28ks"; sys.path.insert(0, str(H)); import hubpin
if os.name == "nt": import winmem
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 80)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
WIN = os.name == "nt"; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r28ksw"; tmp.mkdir(parents = True, exist_ok = True); pw = "r28ks-" + secrets.token_hex(8); O = out.parent / "r28ks"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout))
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
MODELS = {"H": ("unsloth/MiniMax-H3-GGUF", dict(model_kind = "gguf", gguf_filename = "minimax_h3_fl2va_pruned-Q4_K.gguf"), (864, 480, 124)), "L": ("Lightricks/LTX-2.5-Diffusers", {}, (1280, 704, 121)), "5": ("unsloth/Wan2.2-TI2V-5B-GGUF", dict(model_kind = "gguf", gguf_filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf"), (1280, 704, 49)), "AD": ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", dict(transformer_quant = "none"), (832, 480, 81)), "5D": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", dict(transformer_quant = "none"), (1280, 704, 49)),
          "A": ("QuantStack/Wan2.2-T2V-A14B-GGUF", dict(model_kind = "gguf", gguf_filename = "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"), (832, 480, 81))}
ARMS = {"ref": (None, None), "off": ("0", None), "new": (None, None), "att": ("0", "1"), "both": (None, "1"), "main": (None, None), "patch": (None, None), "auto": (None, None)}
TRIG = {"H": "", "L": "", "5": "HST style HD film, early 1900s, ", "A": ""}
PROMPTS = ["a red fox trots through fresh snow in a pine forest at dawn, its breath steaming, soft golden light between the trees", "a baker lifts a tray of warm bread out of a stone oven and smiles, flour on the apron, a wooden kitchen",
           "a small wooden sailing boat rocks on a calm lake at sunset while a boy waves from it", "a yellow tram drives through a narrow old town street in the rain, people with umbrellas, wet cobblestones", "a chef cuts vegetables fast on a wooden board, close view of the hands, steam behind",
           "waves break on black rocks below a lighthouse, sea birds in the wind, grey morning", "an old woman knits in an armchair beside a window, a cat sleeps on the sill", "a potter shapes a tall vase on a turning wheel, wet clay, both hands around it",
           "a young woman with curly red hair laughs and turns her head towards the camera on a windy beach", "a motorcyclist rides fast along a coast road, the rocks and the guard rail rush past, late sun",
           "a waiter pours red wine into a glass at a candle-lit table, close view of the hand and the glass", "a mountain stream runs over mossy stones between ferns, soft light, slow camera move forward",
           "two children fly a green kite on a hill, long grass bends in the wind, white clouds", "a street musician plays the violin in front of a shop window at night, people walk past behind him"]
KEEP = re.compile(r"h3_|sd_cpp|refus|mmap|max-vram|r28ks:|conv3d|prebuil|untiled|offload|quant|gguf_w8a8|int8_attention|video\.loaded|speed_optims|out of memory|OutOfMemory|Traceback|lora|memory_plan|attention", re.I)
GPU = [f for d in __import__("glob").glob("/sys/class/drm/card*/device") if Path(d, "mem_info_vram_used").exists() for f in (d + "/mem_info_vram_used", d + "/mem_info_gtt_used")]


MEM = '''# the server's own graphics memory, 5 times a second: time, allocated, reserved, highest allocated
import os, sys, threading, time
def _w():
    f = None
    while True:
        time.sleep(0.2)
        try:
            t = sys.modules.get("torch")
            if t is None or not t.cuda.is_initialized(): continue
            f = f or open(os.path.join(os.environ["R28KS_MEM"], "mem_%d.txt" % os.getpid()), "a", buffering = 1)
            f.write("%.2f %d %d %d\\n" % (time.time(), t.cuda.memory_allocated(0), t.cuda.memory_reserved(0), t.cuda.max_memory_allocated(0)))
        except Exception: pass
threading.Thread(target = _w, daemon = True).start()
def _small():
    G = 1 << 30
    while True:
        h = sys.modules.get("core.inference.video_minimax_h3"); v = sys.modules.get("core.inference.video")
        if h is not None and v is not None and hasattr(h, "h3_native_live_fit") and hasattr(v, "VideoBackend") and hasattr(v, "_h3_resident_free_bytes"):
            v._h3_resident_free_bytes = lambda *a, **k: 15 * G
            if os.name == "nt": h.h3_native_host_budgets = lambda: (28 * G, 4 * G)
            else: h.amdgpu_gtt_reading = lambda *a, **k: (15 * G, True)
            print("r28ks: small PC told", flush = True); return
        time.sleep(0.02)
if os.environ.get("R28KS_SMALL"): threading.Thread(target = _small, daemon = True).start()
_here = os.path.dirname(os.path.abspath(__file__))
for _d in sys.path:
    _p = os.path.join(_d or ".", "sitecustomize.py")
    if os.path.isfile(_p) and os.path.abspath(os.path.dirname(_p)) != _here:
        exec(compile(open(_p, encoding = "utf-8").read(), _p, "exec"), {"__name__": "sitecustomize", "__file__": _p}); break
'''


def own_peak(folder, t, end = 1e12):
    """Highest (allocated, reserved, highest allocated) in GiB of the server since t: works on Windows too, and no other job counts."""
    b = [0, 0, 0]
    for f in Path(folder).glob("mem_*.txt"):
        for l in f.read_text().splitlines():
            v = l.split()
            if len(v) == 4 and float(v[0]) >= t and float(v[0]) <= end: b = [max(p, int(q)) for p, q in zip(b, v[1:])]
    return [round(q / 2**30, 2) for q in b]


class Eng(threading.Thread):
    """The engine process and, on Linux, the scope around the server, twice a second."""
    def __init__(self, srv, lim): super().__init__(daemon = True); self.rows = []; self.srv, self.lim, self.on, self.r = srv, lim, True, {"private": 0, "swap": 0, "free": None, "args": None}; self.start()
    def run(self):
        import psutil
        G = 1 << 30; gpu = {}; rows = self.rows
        while self.on:
            try:
                if WIN:
                    row = {"t": round(time.time(), 1), **{k: round(v / G, 3) for k, v in winmem.system().items()}}
                    for q in psutil.Process(self.srv.pid).children(recursive = True):
                        if q.name().lower().startswith(("sd-server", "sd-cli")):
                            g = gpu.get(q.pid) or gpu.setdefault(q.pid, winmem.Gpu(f"pid_{q.pid}_*")); v = g.read(); m = q.memory_info()
                            row.update(pid = q.pid, private = round(m.private / G, 3), rss = round(m.rss / G, 3), **{k.split()[0].lower(): round(x[0] / G, 3) for k, x in v.items()}, instances = v["Shared Usage"][1])
                    rows.append(row); time.sleep(0.5)
                for q in psutil.Process(self.srv.pid).children(recursive = True):
                    if q.name().lower().startswith(("sd-server", "sd-cli")):
                        m = q.memory_info(); self.r["private"] = max(self.r["private"], round((getattr(m, "private", None) or (m.rss - m.shared)) / G, 2)); self.r["args"] = [x for x in q.cmdline() if "gguf" not in x and "safetensors" not in x][1:]
                if self.lim:
                    g = "/sys/fs/cgroup" + open(f"/proc/{self.srv.pid}/cgroup").read().strip().split("::")[-1]
                    if "r28ks" in g:
                        st = {l.split()[0]: int(l.split()[1]) for l in open(g + "/memory.stat")}; free = round((self.lim - (int(open(g + "/memory.current").read()) - st["inactive_file"] - st["active_file"])) / G, 2)
                        self.r["free"] = free if self.r["free"] is None else min(free, self.r["free"]); self.r["swap"] = max(self.r["swap"], round(int(open(g + "/memory.swap.current").read()) / G, 2)); self.r["scope"] = g[-40:]
            except Exception as x: self.r["err"] = repr(x)[:150]
            time.sleep(0.5)


class Peak(threading.Thread):
    def __init__(self): super().__init__(daemon = True); self.gpu = 0; self.on = True; self.start()
    def run(self):
        while self.on:
            if GPU: self.gpu = max(self.gpu, sum(int(Path(f).read_text()) for f in GPU))
            time.sleep(0.2)
    def end(self): self.on = False; self.join(); return round(self.gpu / 2**30, 2)


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL); srv.wait(60); return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def serve(n, model, arm, clips):
    from studio_client import StudioClient
    name = f"{n}_{model}_{arm}"; x = {"name": name, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{name}.log"; be = head / "studio" / "backend"; repo, kw, size = MODELS[model]; print(name, "model", repo, flush = True); w8, at = ARMS[arm]; lora = any(k[0] in "lh" for k in clips)
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / "user"; (uh / "studio").mkdir(parents = True, exist_ok = True)  # one home per tree: the second server of a tree finds its kernels
    md = tmp / f"mem_{name}"; md.mkdir(exist_ok = True); (md / "sitecustomize.py").write_text(MEM, encoding = "utf-8")
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join((str(be), str(md))), R28KS_MEM = str(md), **({"R28KS_SMALL": "1"} if arm != "ref" else {}), **({"UNSLOTH_DIFFUSION_SD_CPP_MMAP": "0"} if arm == "main" else {}), UNSLOTH_STUDIO_HOME = str(uh / "studio"), **({} if n else {"UNSLOTH_STUDIO_PASSWORD": pw}), **({"UNSLOTH_DIFFUSION_GGUF_W8A8": w8} if w8 else {}), **({"UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL": at} if at else {}), **({} if WIN else {"HOME": str(uh), "XDG_CACHE_HOME": str(uh / ".cache")}))
    LIM = 22 << 30; pre = [] if WIN or arm == "ref" else ["systemd-run", "--user", "--scope", "-q", f"--unit=r28ks-{os.getpid()}-{n}", "-p", f"MemoryMax={LIM}", "-p", "MemorySwapMax=8G"]; e.setdefault("XDG_RUNTIME_DIR", "" if WIN else f"/run/user/{os.getuid()}")
    srv = subprocess.Popen([*pre, sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        eng = Eng(srv, LIM if pre else None); x["engine"] = eng.r; c.login(); t = time.time(); c.video_load(repo, timeout = 4000, poll = 0.3, memory_mode = "auto", **({"loras": [("lightx2v/Wan2.2-Distill-Loras", 1.0)]} if lora else {}), **kw); x["optims"] = c.video_status().get("speed_optims"); x["load_s"] = round(time.time() - t, 1); print(name, "LOAD", x["load_s"], x["optims"], *[l[:400] for l in log().splitlines() if KEEP.search(l)][-14:], sep = "\n", flush = True); save()
        for i, k in enumerate(clips):
            y = {"clip": k, "i": i}; x["clips"].append(y); ph = []; st = {}; W, HH, N = (1280, 720, 81) if k[0] in "wh" else size; m = int(k[1:]); pk = Peak(); t = time.time(); c.video_generate(TRIG[model[0]] + PROMPTS[m], width = W, height = HH, num_frames = N, seed = (1234 if m < 8 else 7400) + m, **({"steps": 4, "guidance": 1.0} if k[0] == "t" else {"steps": 4} if k[0] in "fs" else {}))
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not ph or ph[-1][0] != q.get("phase"): ph.append((q.get("phase"), round(time.time() - t, 2)))
                if q.get("step") and q.get("phase") == "denoise": st.setdefault(q["step"], time.time() - t)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 5400 or (time.time() - T0) / 60 > a.lim + 30 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.2)
            y["s"] = round(time.time() - t, 1); y["phases"] = ph; y["peak_gib"] = pk.end(); y["at"] = [round(t, 1), round(time.time(), 1)]; y["own_gib"] = own_peak(md, t); y["own_phase"] = [[u[0], own_peak(md, t + u[1], t + v[1])[:2]] for u, v in zip(ph, ph[1:])]; q0 = [st[z] for z in sorted(st)]; y["step_s"] = [round(v - u, 2) for u, v in zip(q0, q0[1:])]
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            (O / f"{name}_{i}_{k}.mp4").write_bytes(c.video_file(q["video"]["id"])); print(name, json.dumps(y), flush = True); save()
            if i == 0:  # the kernels of the first clip are built beside it: wait until that is over
                w = time.time()
                while time.time() - w < 900:
                    s = log(); m = re.findall(r"prebuilding (\d+) conv3d variants", s); d = re.findall(r"prebuild child: \[(\d+)/(\d+)\]", s)
                    if not m or (d and d[-1][0] == d[-1][1]): break
                    time.sleep(3)
                time.sleep(25); x["build_wait_s"] = round(time.time() - w, 1)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        [(O / f"{name}_mem.json").write_text(json.dumps(z.rows), encoding = "utf-8") for z in threading.enumerate() if isinstance(z, Eng)]; stop(srv); [setattr(z, "on", False) for z in threading.enumerate() if isinstance(z, Eng)]; L = [l for l in log().splitlines() if "assword" not in l and pw not in l] if lp.exists() else []; (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        for f in [*md.glob("mem_*.txt"), *md.glob("state_*.jsonl")]: shutil.copy(f, O / f"{name}_{f.name}")
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    if WIN:  # the counters must answer before anything is downloaded
        z = winmem.Gpu("*").read(); r["counter_check"] = {k: [round(v[0] / 2**30, 3), v[1]] for k, v in z.items()}; r["system"] = winmem.system(); print(json.dumps([r["counter_check"], r["system"]]), flush = True)
        if not z["Shared Usage"][1]: raise RuntimeError("Windows gives no GPU Process Memory")
    import torch; r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    for n, q in enumerate(a.plan.split(",")): m, t, s = q.split(":"); serve(n, m, t, s.split("+"))
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
