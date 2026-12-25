#!/usr/bin/env python3
"""LoRAs on the Wan 2.2 GGUF video models in Studio on a Radeon 8060S, everything on Auto; a new server per arm, arms named MODEL.WHAT[n] in --order.
MODEL: 5 = TI2V-5B GGUF Q4_K_M, 5D = the 16-bit 5B, A = T2V-A14B GGUF Q4_K_M pair, AD = the 16-bit A14B.  WHAT: F = head, load with the LoRA and one warm-up clip, not counted; M = base without a LoRA; P = head without;
S = head with the LoRA (A14B: the 4-step pair of Studio's list); T = base with it (16-bit); B = Stop, half strength, LoRA taken out again (5B: 49 frames, 4 steps, guidance 1, as M4); SD = one clip of the A14B pair at 1280x720; X = the base's refusal and a LoRA of another model.  M4 / P4: 4 steps, guidance 1, no LoRA.
C = base, 5B: the same clip while the VAE's kernels are being built and again once they are; S3 / T3 / P3 / M3: 5B, three prompts, 49 frames, the family's own steps.  AQ = the A14B pair as Q8_0, runs only when the 16-bit pair (AD) failed.  D models run on the base plus the attention fix of the 16-bit A14B (r24n/r25h.diff)."""
import argparse, glob, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r24n"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "5.F,5.M1,5.P1,5.S1,5.P2,5.M2,5.X"); p.add_argument("--clips", type = int, default = 2)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R24N_LIMIT_MIN", "170")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24n"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r24n-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
disk = lambda: round(shutil.disk_usage(tmp).free / 1e9, 1)
err = lambda e: str(getattr(e, "detail", e))[:900]
TRIG = {"5": "HST style HD film, early 1900s, ", "A": ""}
PROMPTS = ["a red fox trots through fresh snow in a pine forest at dawn, its breath steaming, soft golden light between the trees", "a baker lifts a tray of warm bread out of a stone oven and smiles, flour on the apron, a wooden kitchen",
           "a small wooden sailing boat rocks on a calm lake at sunset while a boy waves from it"]
M = {"5": ("unsloth/Wan2.2-TI2V-5B-GGUF", dict(model_kind = "gguf", gguf_filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf"), (1280, 704, 121)), "5D": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", dict(transformer_quant = "none"), (1280, 704, 121)),
     "A": ("QuantStack/Wan2.2-T2V-A14B-GGUF", dict(model_kind = "gguf", gguf_filename = "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"), (832, 480, 81)), "AD": ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", dict(transformer_quant = "none"), (832, 480, 81)),
     "AQ": ("QuantStack/Wan2.2-T2V-A14B-GGUF", dict(model_kind = "gguf", gguf_filename = "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q8_0.gguf"), (832, 480, 81))}
LORA = {"5": "AlekseyCalvin/HSToric_Color_Wan2.2_5B_LoRA_BySilverAgePoets:HSToric_color_Wan22_5b_LoRA.safetensors", "A": "lightx2v/Wan2.2-Distill-Loras"}
OTHER = "CQdesign/LTX-2.5-CQ-Video-and-Image-Enhancer-LoRAs:ltx2.5-CQ-enhancer-lora-V2.safetensors"
KEEP = re.compile(r"gguf_w8a8|video\.loaded|lora|parity probe|out of memory|OutOfMemory|retry|load_failed|offload|different model|memory_plan|Traceback|refus|sampler|scheduler", re.I)
GPU = [f for d in glob.glob("/sys/class/drm/card*/device") if Path(d, "mem_info_vram_used").exists() for f in (d + "/mem_info_vram_used", d + "/mem_info_gtt_used")]


class Peak(threading.Thread):
    """Highest memory the card held and lowest free RAM while a load or a clip runs."""
    def __init__(self): super().__init__(daemon = True); self.gpu = 0; self.ram = 1 << 60; self.on = True; self.start()
    def run(self):
        while self.on:
            if GPU: self.gpu = max(self.gpu, sum(int(Path(f).read_text()) for f in GPU))
            self.ram = min(self.ram, int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024); time.sleep(0.2)
    def end(self): self.on = False; self.join(); return {"gpu_gb": round(self.gpu / 1e9, 2), "ram_free_gb": round(self.ram / 1e9, 1)}


def clip(c, x, name, prompt, size, seed, stop_at = None, **kw):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    w, h, n = size; pk = Peak(); t = time.time(); seen = {}; phases = []; cancel = None; k = {"name": name, "size": size, "asked": kw}; x["clips"].append(k)
    c.video_generate(prompt, width = w, height = h, num_frames = n, seed = seed, **kw)
    while True:
        q = c.video_generate_progress(timeout = 120); now = time.time() - t; ph = q.get("phase")
        if not phases or phases[-1][1] != ph: phases.append((round(now, 2), ph))
        if q.get("active") and q.get("step") and ph in (None, "denoise"): seen.setdefault(q["step"], now); k["total"] = q.get("total_steps")
        if stop_at and cancel is None and q.get("step", 0) and q["step"] >= stop_at: c.video_cancel(); cancel = time.time()
        if not q.get("active") and (ph in ("completed", "failed", "cancelled") or q.get("error") or cancel): break
        if now > 7200: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    k.update(s = round(time.time() - t, 2), steps_at = [round(seen[i], 2) for i in sorted(seen)], phases = phases, **pk.end()); save()
    if cancel: k["stop_s"] = round(time.time() - cancel, 2); k["end"] = ph; print(x["arm"], k, flush = True); return
    if ph != "completed": raise RuntimeError(f"clip {ph}: {q.get('error')}")
    d = c.video_file(q["video"]["id"]); f = out.with_name(f"{x['arm']}_{name}.mp4"); f.write_bytes(d); k["mp4"] = hashlib.sha256(d).hexdigest()[:16]; k["record"] = {i: q["video"].get(i) for i in ("steps", "guidance", "baked_loras", "seed")}
    try:
        import av
        with av.open(str(f)) as v: k["frames"] = hashlib.sha256(b"".join(fr.to_ndarray(format = "rgb24").tobytes() for fr in v.decode(video = 0))).hexdigest()[:16]
    except Exception as e: k["frames_error"] = repr(e)[:200]
    print(x["arm"], k, flush = True); save()


def load(c, x, model, loras = None):
    repo, kw, _ = M[model]; pk = Peak(); t = time.time(); L = {"loras": loras}; x["loads"].append(L)
    try: c.video_load(repo, timeout = 9000, poll = 0.3, memory_mode = "auto", **({"loras": loras} if loras else {}), **kw)
    finally: L.update(s = round(time.time() - t, 1), disk_free_gb = disk(), **pk.end()); save()
    st = c.video_status(); x["full_status"] = st; L["status"] = {k: v for k, v in st.items() if k in ("base_repo", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_optims", "attention_backend", "lora_fuse", "baked_lora_specs", "lora_refusal", "model_kind", "defaults", "vram", "memory", "resolved")}
    print(x["arm"], json.dumps(L)[:1800], flush = True); save()


def refused(c, x, what, call):
    t = time.time()
    try: call(); x[what] = {"refused": None}
    except Exception as e: x[what] = {"refused": err(e), "s": round(time.time() - t, 1)}
    print(x["arm"], what, x[what], flush = True); save()


def settle(x, model, what):
    """Waits until no child builds VAE kernels any more, 25 min at most."""
    lp = tmp / f"server_{model}.{what}.log"; t = time.time(); quiet = 0; n = d = 0
    while time.time() - t < 1500 and quiet < 15:
        L = lp.read_text(encoding = "utf-8", errors = "replace"); n, d = L.count("vae_prebuild: building"), L.count("vae_prebuild: child exited"); quiet = quiet + 1 if d >= n else 0; time.sleep(1)
    x.setdefault("settle", []).append({"s": round(time.time() - t, 1), "started": n, "ended": d}); print(x["arm"], "settle", x["settle"][-1], flush = True); save()


def body(c, x, model, what):
    kind = model[0]; size = M[model][2]; lora = [(LORA[kind], 1.0)]; say = lambda i: TRIG[kind] + PROMPTS[i]; w = what.rstrip("0123456789") if what not in ("M4", "P4") else what
    kw = {"steps": 4, "guidance": 1.0} if what in ("M4", "P4") else {}
    if w == "X":
        repo, k, _ = M[model]
        refused(c, x, "wrong_lora_plan", lambda: c.video_download_plan(repo, loras = [(OTHER, 1.0)], **k)); refused(c, x, "wrong_lora_load", lambda: load(c, x, model, [(OTHER, 1.0)]))
        x["plan"] = [(e["repo_id"], round(e["bytes"] / 1e9, 2)) for e in c.video_download_plan(repo, loras = lora, **k).get("entries", [])]; print("plan", x["plan"], flush = True); return
    if w == "R": return refused(c, x, "main_lora", lambda: load(c, x, model, lora))
    if w == "C":
        load(c, x, model); k4 = {"steps": 4, "guidance": 1.0}; clip(c, x, "cold", say(0), (1280, 704, 49), 1234, **k4); settle(x, model, what); clip(c, x, "warm", say(0), (1280, 704, 49), 1234, **k4); settle(x, model, what); clip(c, x, "warm2", say(0), (1280, 704, 49), 1234, **k4); return
    load(c, x, model, lora if w in ("F", "S", "SD", "T", "B") else None)
    if model == "5" and (w == "B" or kw): size, kw = (1280, 704, 49), {"steps": 4, "guidance": 1.0}
    if w == "SD": return clip(c, x, "full", say(0), (1280, 720, 81), 1234)
    if w == "F": return clip(c, x, "warm", say(2), (size[0], size[1], 17), 7, **({} if kind == "A" else {"steps": 4}))
    if w == "B":
        clip(c, x, "stopped", say(1), size, 1235, stop_at = 2, **kw); settle(x, model, what); clip(c, x, "after_stop", say(0), size, 1234, **kw)
        if kind == "5": clip(c, x, "again", say(0), size, 1234, **kw)
        load(c, x, model, [(LORA[kind], 0.5)]); clip(c, x, "half", say(0), size, 1234, **kw); load(c, x, model); clip(c, x, "removed", say(0), size, 1234, steps = 4, guidance = 1.0); return
    if what[1:] == "3" and kind == "5": size = (1280, 704, 49)
    for i in range(3 if what[1:] == "3" else a.clips): clip(c, x, f"p{i}", say(i), size, 1234 + i, **kw)


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    model, what = arm.split("."); x = {"arm": arm.replace(".", ""), "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": disk(), "clips": [], "loads": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    if x["at_min"] > LIM: x["error"] = "time limit"; return save()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(be), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.5)
        c.login(); time.sleep(float(os.environ.get("R24N_SETTLE", "10"))); body(c, x, model, what)
    except Exception as ex: x["error"] = err(ex)
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{x['arm']}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        x["events"] = [l[:460] for l in L if KEEP.search(l)][:60]
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-15:], sep = "\n", flush = True)
        save(); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = disk(); print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "WAN_FAMILIES" in (d / "core/inference/video_gguf_lora.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        fix = tmp / "fixbase"; shutil.rmtree(fix, ignore_errors = True); shutil.copytree(base.parents[1] / "studio" / "backend", fix / "studio" / "backend", symlinks = True)
        q = subprocess.run(["patch", "-p1", "--forward", "-i", str(H / "r25h.diff")], cwd = fix, capture_output = True, text = True); assert q.returncode == 0, (q.stdout + q.stderr)[-600:]
        r["fix_tree"] = "_once_per_trace" in (fix / "studio/backend/core/inference/diffusion_attention.py").read_text(encoding = "utf-8"); assert r["fix_tree"]; import importlib.metadata as im; r["versions"] = {n: im.version(n) for n in ("peft", "transformers", "diffusers", "torchao", "accelerate")}; print(r["versions"], flush = True)
        for arm in a.order.split(","):
            model, what = arm.split(".")
            if model == "AQ" and not any(q["arm"].startswith("AD") and q.get("error") for q in r["runs"]): continue
            serve(arm, fix / "studio" / "backend" if model.endswith("D") else base if what[0] in "MTRC" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
