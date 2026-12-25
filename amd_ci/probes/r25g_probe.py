#!/usr/bin/env python3
"""LTX-2.5 (Diffusers) with a LoRA on a Radeon 8060S over Studio's HTTP routes, 1280x704, 121 frames, everything on Auto. A new server per part.
Parts, letter + number of clips + a + first prompt: P head with the style LoRA, T base with it (the released 16-bit denoiser), N base with it at Speed off (a second 16-bit kernel), I head without a LoRA, M base without one,
D base without one at 16 bits, W base without one on a new installation: one clip at once, the same clip again when the video decoder's kernels are built.
"s" behind it: then strength 0.4 and back to 0.8 on the loaded model, one clip each of the part's first prompt. Every part but W waits for that kernel build before its first clip."""
import argparse, glob, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r25g"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "W1a8,T4a8,P4a8,P4a12s,T4a12,I1a8")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R25G_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r25g"; tmp.mkdir(parents = True, exist_ok = True); home = tmp / "home"; home.mkdir(exist_ok = True); pw = "r25g-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), GPU_PINNED_MIN_XFER_SIZE = "4194304")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
disk = lambda: round(shutil.disk_usage(tmp).free / 1e9, 1)
err = lambda e: str(getattr(e, "detail", e))[:900]
MODEL = "unsloth/LTX-2.5-FP8"
STYLE = "EllaPriest45/LTX2.5_styles:3D Animation Style - LTX2.5 - 3dsrx,txttovideo 0.8str,imagetovideo 0.4str.safetensors"
CQ = "CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs:ltx2.5-CQ-enhancer-lora-V2.safetensors"
KEEP = re.compile(r"transformer_quant|\.loaded|lora|out of memory|OutOfMemory|load_failed|offload|int8_attention|native_hosted|unified|Traceback|refus|parity probe|vae_prebuild|prebuilding", re.I)
GPU = [f for d in glob.glob("/sys/class/drm/card*/device") for f in (d + "/mem_info_vram_used", d + "/mem_info_gtt_used") if Path(f).exists()]
PROMPTS = [
    "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong.",
    "A paper boat drifts down a rain-soaked city gutter at dusk, neon reflections rippling; distant traffic and rain patter.",
    "A glassblower turns a glowing orange vase over a furnace in a dim workshop, sparks drifting; the roar of the flame.",
    "A wooden sailing boat leans into the wind on a bright blue bay, spray over the bow; flapping canvas and gulls.",
    "A brown horse gallops along a wet beach at sunset, sand flying from its hooves; steady hoofbeats and surf.",
    "A baker pulls a tray of round loaves out of a brick oven and sets it on a floury table; crackling crust and quiet kitchen noise.",
    "A yellow tram climbs a steep cobbled street between tiled houses, people wait at the stop; a bell and grinding wheels.",
    "A campfire burns beside a mountain lake at night, embers rising towards the stars; crackling wood and crickets.",
    "A steam train crosses a tall stone viaduct above a misty green valley; chuffing engine and a long whistle.",
    "Hot-air balloons lift off from a dry field at sunrise, their burners glowing; roaring flames and light wind.",
    "A potter's wheel spins a wet clay bowl in a sunlit studio, water running down its side; a soft whirr and dripping.",
    "A lighthouse stands on black cliffs in a storm, waves breaking against the rocks; thunder and crashing water.",
    "A striped cat jumps from a garden wall onto a wooden table with flower pots; a soft thud and buzzing bees.",
    "A windmill turns above a field of red tulips while clouds pass quickly; creaking wood and wind.",
    "A small robot waters plants in a greenhouse, drops shining on the leaves; quiet motors and trickling water.",
    "Snow falls on a lantern-lit wooden bridge over a dark stream; a slow bell and gentle flowing water.",
]


class Watch(threading.Thread):
    """Lowest available RAM and the most the GPU held."""
    def __init__(self): super().__init__(daemon = True); self.low, self.gpu, self.on = 1 << 60, 0, True; self.start()
    def run(self):
        while self.on:
            self.low = min(self.low, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024); self.gpu = max([self.gpu, sum(int(Path(f).read_text()) for f in GPU)]); time.sleep(0.25)
    def end(self): self.on = False; self.join(); return {"ram_low_gb": round(self.low / 1e9, 1), "gpu_gb": round(self.gpu / 1e9, 1)}


def clip(c, x, i, name = None):
    name = name or f"p{i}"; w = Watch(); t = time.time(); k = {"p": name, "marks": []}; x["clips"].append(k); last = None
    c.video_generate("3dsrx, " + PROMPTS[i], width = 1280, height = 704, num_frames = 121, seed = 1234 + i)
    while True:
        q = c.video_generate_progress(timeout = 300); now = time.time() - t; m = (q.get("phase"), q.get("step"), q.get("total_steps"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.2)
    k["s"] = round(time.time() - t, 2); k.update(w.end())
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    k["baked"] = q["video"].get("baked_loras"); f = out.with_name(f"{x['arm']}_{name}.mp4"); f.write_bytes(c.video_file(q["video"]["id"]))
    try:
        import av
        with av.open(str(f)) as v: k["sound"] = hashlib.sha256(b"".join(z.to_ndarray().tobytes() for z in v.decode(audio = 0))).hexdigest()[:16]
        with av.open(str(f)) as v: k["frames"] = hashlib.sha256(b"".join(z.to_ndarray(format = "rgb24").tobytes() for z in v.decode(video = 0))).hexdigest()[:16]
    except Exception as e: k["frames_error"] = repr(e)[:200]
    print(x["arm"], name, k["s"], k.get("frames"), flush = True); save()


def built(lp, x):
    """Waits until the child that builds the video decoder's kernels has ended, where this server started one."""
    t = time.time(); has = lambda k: k in lp.read_text(encoding = "utf-8", errors = "replace")
    if not has("building rocm conv3d"): x["built"] = "no build started"; return
    while not has("vae_prebuild: child exited"):
        if time.time() - t > 1500: raise RuntimeError("the decoder kernels were not built in 25 min")
        time.sleep(2)
    x["built"] = round(time.time() - t, 1); print(x["arm"], "waited for the decoder kernels", x["built"], "s", flush = True)


def load(c, x, loras, **kw):
    w = Watch(); t = time.time(); L = {"loras": loras}; x["loads"].append(L); c.video_load(MODEL, timeout = 6000, poll = 0.2, **({"loras": loras} if loras else {}), **kw)
    L["s"] = round(time.time() - t, 1); L.update(w.end()); st = c.video_status(); L["disk_free_gb"] = disk()
    L["status"] = {k: st.get(k) for k in ("transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_optims", "attention_backend", "lora_fuse", "lora_strength_in_place", "baked_lora_specs", "lora_refusal")}; print(x["arm"], json.dumps(L)[:1500], flush = True); save()


def pinned(be):
    """The PEFT and transformers of a normal Studio install (requirements/extras-no-deps.txt), put in where this one has others."""
    want = {m[1]: m[2] for l in (be / "requirements/extras-no-deps.txt").read_text(encoding = "utf-8").splitlines() if (m := re.match(r"(peft|transformers)==([\d.]+)\s*(?:;\s*python_version >=.*)?$", l))}
    look = lambda: json.loads(subprocess.check_output([sys.executable, "-c", "import json, importlib.metadata as m; print(json.dumps({k: m.version(k) for k in ('peft', 'transformers', 'diffusers', 'torchao', 'torch', 'accelerate')}))"], text = True).splitlines()[-1])
    r["versions_found"] = got = look(); r["versions_pinned"] = want; bad = [f"{k}=={v}" for k, v in want.items() if got[k] != v]
    if bad:
        for cmd in (["uv", "pip", "install", "--python", sys.executable, "--no-deps", *bad], [sys.executable, "-m", "pip", "install", "--no-deps", *bad]):
            try: q = subprocess.run(cmd, capture_output = True, text = True, timeout = 900); print(cmd[0], q.returncode, q.stderr[-400:], flush = True)
            except Exception as e: print(repr(e)[:300], flush = True); continue
            if q.returncode == 0: break
    r["versions"] = look(); print("VERSIONS found", got, "used", r["versions"], flush = True); save()
    assert len(want) == 2 and all(r["versions"][k] == v for k, v in want.items()), (want, r["versions"])


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(part, n, be):
    from studio_client import StudioClient
    if (time.time() - T0) / 60 > LIM: r["runs"].append({"arm": part, "error": "time limit"}); save(); return
    kind, clips, first, more = re.fullmatch(r"([A-Z])(\d)a(\d+)(s?)", part).groups(); first = int(first); arm = f"{n}{kind}"
    x = {"arm": arm, "part": part, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": disk(), "clips": [], "loads": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); time.sleep(8); loras = {"P": [(STYLE, 0.8)], "T": [(STYLE, 0.8)], "N": [(STYLE, 0.8)], "E": [(CQ, 1.0)]}.get(kind); kw = {"speed_mode": "off", "text_encoder_quant": "int8"} if kind == "N" else {"transformer_quant": "off"} if kind == "D" else {}
        try: q = c.video_download_plan(MODEL, **({"loras": [{"id": i, "weight": w} for i, w in loras]} if loras else {}), **kw); x["plan"] = {"required_gb": round(q["required_bytes"] / 1e9, 2), "to_load_gb": round(q["total_bytes"] / 1e9, 2), "files": [f for z in q["entries"] for f in z["files"] if f.endswith(".safetensors") and "/" not in f or f.startswith("transformer/diff")]}
        except Exception as ex: x["plan"] = err(ex)
        print(arm, x["plan"], flush = True); load(c, x, loras, **kw)
        if kind == "W": clip(c, x, first, "cold")
        built(lp, x)
        for i in range(first, first + int(clips)): clip(c, x, i)
        if more: load(c, x, [(STYLE, 0.4)]); clip(c, x, first, "s04"); load(c, x, [(STYLE, 0.8)]); clip(c, x, first, "s08")
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:460] for l in L if KEEP.search(l)][:70]; out.with_name(f"server_{arm}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-20:], sep = "\n", flush = True)
        save(); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["pool_gib"] = [round(v / 2**30, 1) for v in torch.cuda.mem_get_info()] if r["gpu"] else None; r["disk_free_gb"] = disk(); print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "def beside_hosted" in (d / "core/inference/video_lora.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        pinned(head)
        for n, part in enumerate(a.order.split(",")): serve(part, n, base if part[0] in "TNMDW" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
