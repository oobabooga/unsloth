#!/usr/bin/env python3
"""LoRAs on the LTX-2.5 GGUF (distilled UD-Q4_K_XL) in Studio, everything on Auto. M = base checkout without a LoRA, P = head without one, S / C = head with one published LoRA, B = head with both, then the same
server without any (equal to M?), D = head with the 8.9 GB rank 450 LoRA, X = the base's refusal and a LoRA of another model. A new server per arm; the base state only names the card."""
import argparse, glob, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r20q"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R20Q_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r20q"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r20q-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PROMPTS = ["3dsrx, a red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.", "3dsrx, a baker lifts a tray of warm bread out of a stone oven and smiles; the fire crackles.", "3dsrx, a small wooden sailing boat rocks on a calm lake at sunset while a boy waves from it; water laps at the hull."]
FOX = "3dsrx, a red fox walks through a snowy pine forest at sunrise, its breath visible in the cold air, soft golden light between the trees, birds singing."
BIG, SMALL = (1280, 704, 121), (768, 512, 49)
STYLE = "EllaPriest45/LTX2.5_styles:3D Animation Style - LTX2.5 - 3dsrx,txttovideo 0.8str,imagetovideo 0.4str.safetensors"
CQ = "CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs:ltx2.5-CQ-enhancer-lora-V2.safetensors"
R450 = "comfyicu/LTX-2.5:loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
WAN = "Remade-AI/Squish"
KEEP = re.compile(r"gguf_w8a8|video\.loaded|lora_bake|parity probe|out of memory|OutOfMemory|retry|load_failed|offload|different model|baked into the bfloat16", re.I)
GPU = [f for d in glob.glob("/sys/class/drm/card*/device") if Path(d, "mem_info_vram_used").exists() for f in (d + "/mem_info_vram_used", d + "/mem_info_gtt_used")]


class Peak(threading.Thread):
    """Highest memory the card held and lowest free RAM while a load or a clip runs."""
    def __init__(self): super().__init__(daemon = True); self.gpu = 0; self.ram = 1 << 60; self.on = True; self.start()
    def run(self):
        while self.on:
            if GPU: self.gpu = max(self.gpu, sum(int(Path(f).read_text()) for f in GPU))
            else:
                try: self.gpu = max(self.gpu, int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text = True)) << 20)
                except Exception: pass
            self.ram = min(self.ram, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024)
            time.sleep(0.2)
    def end(self): self.on = False; self.join(); return {"gpu_gb": round(self.gpu / 1e9, 2), "ram_free_gb": round(self.ram / 1e9, 1)}


def clip(c, x, name, prompt, size, seed):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    w, h, n = size; pk = Peak(); t = time.time(); seen = {}
    c.video_generate(prompt, width = w, height = h, num_frames = n, seed = seed)
    while True:
        q = c.video_generate_progress(timeout = 60)
        if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], time.time() - t)
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if time.time() - t > 2400: raise RuntimeError("clip timeout")
        time.sleep(0.15)
    k = {"name": name, "size": size, "s": round(time.time() - t, 1), "steps_at": [round(seen[i], 2) for i in sorted(seen)], **pk.end()}; x["clips"].append(k)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); f = out.with_name(f"{x['arm']}_{name}.mp4"); f.write_bytes(d)
    k["mp4"] = hashlib.sha256(d).hexdigest()[:16]; k["baked"] = q["video"].get("baked_loras")
    try:
        import av
        with av.open(str(f)) as v: k["frames"] = hashlib.sha256(b"".join(fr.to_ndarray(format = "rgb24").tobytes() for fr in v.decode(video = 0))).hexdigest()[:16]
    except Exception as e: k["frames_error"] = repr(e)[:200]
    print(x["arm"], k, flush = True); save()


def load(c, x, loras, **kw):
    pk = Peak(); t = time.time(); kw = {"memory_mode": "auto", **x.get("load", {}), **kw}
    try: c.video_load("unsloth/LTX-2.5-GGUF", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", timeout = 4800, poll = 0.3, **({"loras": loras} if loras else {}), **kw)
    finally: x.setdefault("loads", []).append({"loras": loras, "s": round(time.time() - t, 1), **pk.end()}); save()
    st = c.video_status(); x["loads"][-1]["status"] = {k: st.get(k) for k in ("offload_policy", "dtype", "speed_optims", "lora_fuse", "baked_lora_specs", "lora_refusal", "model_kind", "attention_backend")}
    x["full_status"] = st; print(x["arm"], x["loads"][-1], flush = True); save()


def refused(c, x, what, call):
    t = time.time()
    try: call(); x[what] = {"refused": None}
    except Exception as e: x[what] = {"refused": str(getattr(e, "detail", e))[:500], "s": round(time.time() - t, 1)}
    print(x["arm"], what, x[what], flush = True); save()


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, body, extra = None, load_kw = None):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": [], "env": extra or {}, "load": load_kw or {}, "at_min": round((time.time() - T0) / 60, 1)}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {}), **(extra or {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(float(os.environ.get("R20Q_SETTLE", "10"))); body(c, x)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:60]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k != "full_status"})[:4000], flush = True); time.sleep(4)


def clips(c, x, n = 3, small = True):
    if small: clip(c, x, "small", FOX, SMALL, 42)
    for i in range(n): clip(c, x, f"p{i}", PROMPTS[i], BIG, 1234 + i)


def fetch(c, x): load(c, x, [(STYLE, 0.8), (CQ, 1.0)])  # files only: every timed load below reads them from the disk
def plain(c, x): load(c, x, None); clips(c, x)
def style(c, x): load(c, x, [(STYLE, 0.8)]); clips(c, x)
def enhancer(c, x): load(c, x, [(CQ, 1.0)]); clips(c, x)
def both(c, x):
    load(c, x, [(STYLE, 0.8), (CQ, 0.5)]); clip(c, x, "both", PROMPTS[0], BIG, 1234)
    load(c, x, None); clip(c, x, "plain_again", PROMPTS[0], BIG, 1234)
def two(c, x): load(c, x, [(STYLE, 0.8)] if x["arm"][0] == "S" else None); clips(c, x, 1)
def rank450(c, x): load(c, x, [(R450, 1.0)]); clips(c, x, 2, False)
def refusals(c, x):
    refused(c, x, "main_lora", lambda: load(c, x, [(STYLE, 0.8)]))
def wrong(c, x):
    refused(c, x, "plan_wrong", lambda: c.video_download_plan("unsloth/LTX-2.5-GGUF", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", loras = [(WAN, 1.0)]))
    refused(c, x, "load_wrong", lambda: load(c, x, [(WAN, 1.0)]))


ARMS = {"F": ("head", fetch), "M": ("base", plain), "P": ("head", plain), "S": ("head", style), "C": ("head", enhancer), "B": ("head", both), "D": ("head", rank450), "XM": ("base", refusals), "XW": ("head", wrong), "M2": ("base", plain),
        **{k + n: ("head", two, e, l) for k in "PS" for n, e, l in (("a", {}, {}), ("i", {"UNSLOTH_DIFFUSION_GGUF_W8A8": "1"}, {}), ("l", {}, {"memory_mode": "low_vram"}))}}  # a: auto, i: INT8 multiply, l: streamed
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(a.checkout).resolve() / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: (d / "core/inference/video_gguf_lora.py").exists() for k, d in trees.items()}
        for arm in os.environ.get("R20Q_ORDER", "F,Pa,Sa,Pi,Si,Pl,Sl").split(","): serve(arm, trees[ARMS[arm][0]], *ARMS[arm][1:])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
