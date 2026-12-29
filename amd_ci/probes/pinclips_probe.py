#!/usr/bin/env python3
"""Two released engine builds, old against new, on Vulkan: video decodes and one picture. Base state only; plan.json says which cells."""
import argparse, base64, hashlib, io, json, os, re, shutil, socket, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "pinclips"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--budget", type = float, default = 42)
PLAN = json.loads((H / "plan.json").read_text())
a, _ = p.parse_known_args(); a.budget = PLAN.get("budget", a.budget); out = Path(a.out).resolve(); R = {"state": a.state, "cells": [], "sum": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "pinclips"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "pinclips"; ART.mkdir(exist_ok = True)
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
REPO = "unsloth/LTX-2.5-GGUF"; F = {"diffusion-model": "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "audio-vae": "vae/ltx-2.5-audio-vae-bf16.safetensors", "llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "up": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}
WIN = os.name == "nt"; U5 = ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf")
MODELS = {"ltx": {k: (REPO, n) for k, n in F.items()}, "ltx_lora": {**{k: (REPO, n) for k, n in F.items()}, "lora": ("TheDivergentAI/LTX2.5-Turbo-Distill-8step-LoRA", "ltx25_turbo_distill_8step_r64.safetensors")},
 "ltx_bf": {**{k: (REPO, n) for k, n in F.items()}, "diffusion-model": (REPO, "distilled/ltx-2.5-22b-distilled-BF16.gguf"), "lora": ("TheDivergentAI/LTX2.5-Turbo-Distill-8step-LoRA", "ltx25_turbo_distill_8step_r64.safetensors")},
 "wan5": {"diffusion-model": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": U5},
 "wan21": {"diffusion-model": ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-1.3B-Q4_K_M.gguf"), "vae": ("QuantStack/Wan2.2-T2V-A14B-GGUF", "VAE/Wan2.1_VAE.safetensors"), "t5xxl": U5},
 "zbase": {"diffusion-model": ("unsloth/Z-Image-GGUF", "z-image-Q4_K_M.gguf"), "vae": ("unsloth/Z-Image-Turbo", "vae/diffusion_pytorch_model.safetensors"), "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")},
 "klein4b": {"diffusion-model": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), "vae": ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"), "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")},
 "zimage": {"diffusion-model": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "vae": ("unsloth/Z-Image-Turbo", "vae/diffusion_pytorch_model.safetensors"), "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")}}
WAN = False
S1 = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]; S2 = [0.85, 0.725, 0.421875, 0.0]; Q1, Q2 = [1.0, 0.909375, 0.0], [0.85, 0.0]
try:
    from core_sigmas import S1 as _1, S2 as _2; S1, S2 = list(_1), list(_2)
except ImportError: pass
def gtt():
    try: return sum(int(f.read_text()) >> 20 for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"))
    except Exception: return 0
class Server:
    n = 0
    def __init__(s, env, exe, extra = ()):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]
        Server.n += 1; s.log = ART / f"engine{Server.n}.log"; s.f = open(s.log, "wb"); e = W / "empty"; e.mkdir(exist_ok = True)
        cmd = [exe, *(x for k in M if k not in ("up", "lora") for x in ("--" + k, M[k])), "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", M["lora"].parent if "lora" in M else e, "--embd-dir", e, *([] if WAN else ["--hires-upscalers-dir", M["up"].parent]), "-v", "--rng", "cpu", *extra]
        s.q = subprocess.Popen(list(map(str, cmd)), stdout = s.f, stderr = subprocess.STDOUT, env = {**ENV, **env, **({} if WIN else {"LD_LIBRARY_PATH": str(exe.parent)})})
        for _ in range(600):
            if s.q.poll() is not None: raise RuntimeError("engine ended: " + s.text()[-600:])
            try: urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/capabilities", timeout = 5).read(); return
            except OSError: time.sleep(0.5)
    def text(s): return s.log.read_text("utf-8", "replace")
    def ask(s, path, body = None): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/sdcpp/v1/{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = 120))
    def media(s, i): return urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/jobs/{i}/media", timeout = 300).read()
    def end(s): s.q.kill(); s.q.wait(60); s.f.close()
def note(x): R["sum"].append(x); print(x, flush = True); save()
def run(c, limit = 1500, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = W, env = {**ENV, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = limit)
    if q.returncode: raise RuntimeError(f"rc {q.returncode}: {c[:200]}\n{q.stdout[-3000:]}")
    return q.stdout
KEPT = {}; LAST = [""]; srv = None; srv_env = None
def frames(b):
    import av, numpy as np
    with av.open(io.BytesIO(b)) as c: return np.stack([f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)])
def cell(name, w, h, n, tiling = None, short = False, ref = None, keep = False, env = {}, arm = "head", seed = 42, args = (), lora = None):
    global srv, srv_env
    if (time.time() - T0) / 60 > a.budget: R["cells"].append({"name": name, "size": f"{w}x{h}x{n}", "error": "no time"}); save(); return
    if srv is not None and (arm, env, args) != srv_env: srv.end(); srv = None
    if srv is None or srv.q.poll() is not None: srv = Server(env, ENG[arm], args); srv_env = (arm, env, args)
    import numpy as np
    at = len(srv.text()); r = {"name": name, "size": f"{w}x{h}x{n}", "tiling": tiling, "seed": seed, "arm": arm, "model": MODEL, "env": env, "args": args, "lora": lora, "latent_cells": (w // 16) * (h // 16) * ((n - 1) // 4 + 1) if WAN else (w // 32) * (h // 32) * ((n - 1) // 8 + 1)}; R["cells"].append(r); peak = [0]; on = [True]
    def watch():
        while on[0]: peak[0] = max(peak[0], gtt()); time.sleep(0.1)
    th = threading.Thread(target = watch, daemon = True); th.start(); t = time.time(); s1, s2 = (Q1, Q2) if short else (S1, S2)
    b = {"prompt": "Ocean waves crash against dark rocks at sunset while seagulls fly past, slow aerial shot", "width": w // 2, "height": h // 2, "video_frames": n, "fps": 24, "seed": seed, "strength": 1.0, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": len(s1) - 1, "sample_method": "euler", "custom_sigmas": s1}, "hires": {"enabled": True, "upscaler": "" if WAN else M["up"].stem, "custom_sigmas": s2}}
    if WAN: b.pop("hires"); b.update(width = w, height = h, sample_params = {"guidance": {"txt_cfg": 5.0}, "sample_steps": (2 if short else 6), "sample_method": "euler", "flow_shift": 8.0})
    if tiling: b["vae_tiling_params"] = tiling
    if lora: b["lora"] = [{"path": M["lora"].name, "multiplier": lora}]
    try:
        j = srv.ask("vid_gen", b); LAST[0] = str(j["id"])
        while True:
            time.sleep(0.4)
            if srv.q.poll() is not None: raise RuntimeError(f"engine ended {srv.q.returncode}")
            k = srv.ask(f"jobs/{j['id']}")
            if k.get("status") in ("completed", "failed", "cancelled"): break
            if time.time() - t > 700: raise RuntimeError("slower than 700 s")
        if k["status"] != "completed": raise RuntimeError(str(k.get("error"))[:300])
        v = frames(srv.media(j["id"])); r["frames"] = len(v); r["std"] = round(float(v.std()), 1); r["sha"] = hashlib.sha256(v.tobytes()).hexdigest()[:16]
        from PIL import Image
        if keep:
            for i in np.linspace(0, len(v) - 1, 13).round().astype(int): Image.fromarray(v[i]).save(ART / f"{name}_{i:03d}.png")
        else: Image.fromarray(v[len(v) // 2]).save(ART / f"{name}_mid.png")
        if ref and ref in KEPT and KEPT[ref].shape == v.shape:
            d = (v.astype(np.int16) - KEPT[ref]); e = [float((x.astype(np.float32) ** 2).mean()) for x in d]; r.update(same = bool((d == 0).all()), mad = round(float(np.abs(d).mean()), 3), psnr = round(float(10 * np.log10(255 ** 2 / max(1e-9, np.mean(e)))), 2), worst_frame_psnr = round(float(10 * np.log10(255 ** 2 / max(1e-9, max(e)))), 2), psnr_per_frame = [round(float(10 * np.log10(255 ** 2 / max(1e-9, x))), 1) for x in e])
        if not ref: KEPT[name] = v
    except Exception as x: r["error"] = f"{type(x).__name__}: {str(x)[:400]}"
    on[0] = False; r["s"] = round(time.time() - t, 1); r["gtt_peak"] = peak[0]; g = srv.text()[at:]; r["compute_mb"] = sorted({l.strip()[-160:] for l in g.replace("\r", "\n").splitlines() if "compute buffer size" in l})
    r["prompt_s"] = [float(x) for x in re.findall(r"get_learned_condition completed, taking ([\d.]+)s", g)]; r["encoder_ms"] = [int(x) for x in re.findall(r"computing (?:LTXAV )?condition graph completed, taking (\d+) ms", g)]; r["prompt_cache"] = re.findall(r"conditioning cache (hit|stored)", g)
    r["decode_s"] = [float(x) for x in re.findall(r"computing vae decode graph completed, taking ([\d.]+)s", g)] or [float(x) for x in re.findall(r"decode_first_stage completed, taking ([\d.]+)s", g)]
    r["tiles"] = len(re.findall(r"temporal tile \d+/\d+", g)) or (re.findall(r"tiles?[^\n]{0,60}", g)[:1] or None); r["log"] = [l[:260] for l in g.replace("\r", "\n").splitlines() if re.search(r"vae|decode|lost|tile|submission|conv|lora|\[E\]|\[W\]", l, re.I)][-30:]
    if r.get("error"): srv.end(); srv = None
    say(json.dumps({k: v for k, v in r.items() if k not in ("log", "psnr_per_frame")})); save(); return r
try:
    for f in () if WIN else ("/sys/module/amdgpu/parameters/lockup_timeout", "/proc/version"):
        try: R[f] = Path(f).read_text().strip()[:200]
        except Exception as e: R[f] = repr(e)[:100]
    if WIN: subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--target", str(W / "site"), "numpy", "av", "pillow", "zstandard", "psutil"], check = True); sys.path.insert(0, str(W / "site"))
    else: subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); subprocess.run([str(W / "v/bin/python"), "-m", "pip", "-q", "install", "numpy", "av", "pillow", "zstandard", "psutil"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    z = W / "base.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), PLAN["base"][0]], check = True)
    if hashlib.sha256(z.read_bytes()).hexdigest() != PLAN["base"][1]: raise RuntimeError("base zip: wrong sha256")
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            if not i.is_dir(): q = W / "base" / Path(i.filename).name; q.parent.mkdir(exist_ok = True); q.write_bytes(f.read(i)); q.chmod(0o755)
    shutil.copytree(W / "base", W / "head"); import zstandard as Z
    for name, (file, sha) in PLAN["head"].items():
        old = (W / "base" / name).read_bytes() if (W / "base" / name).exists() else b""; d = Z.ZstdCompressionDict(old, dict_type = Z.DICT_TYPE_RAWCONTENT) if old else None
        new = Z.ZstdDecompressor(dict_data = d, max_window_size = 1 << 30).decompressobj().decompress((H / file).read_bytes())
        if hashlib.sha256(new).hexdigest() != sha: raise RuntimeError(f"{name}: wrong sha256 after the patch")
        (W / "head" / name).write_bytes(new); (W / "head" / name).chmod(0o755)
    for arm in ("base", "head"): note(f"{arm} " + (W / arm / "UNSLOTH_BUILD.txt").read_text().replace("\n", " ")[:300])
    x = ".exe" if WIN else ""; ENG = {k: W / k / f"sd-server{x}" for k in ("base", "head")}; R["differ"] = [f.name for f in sorted((W / "head").iterdir()) if hashlib.sha256(f.read_bytes()).digest() != hashlib.sha256((W / "base" / f.name).read_bytes()).digest()]; note(f"files that differ between base and head: {R['differ']}")
    if (W / "convtest").exists():
        q = subprocess.run([str(W / "convtest"), "--time"], cwd = W, env = ENV, capture_output = True, text = True, errors = "replace", timeout = 600); (ART / "test.log").write_text(q.stdout + q.stderr); [note(l) for l in q.stdout.splitlines() if l.startswith(("RESULT", "device"))]; note(f"test rc {q.returncode}"); R["test_rc"] = q.returncode
        if PLAN.get("test_off"):
            q = subprocess.run([str(W / "convtest"), "--time"], cwd = W, env = {**ENV, **PLAN["test_off"]}, capture_output = True, text = True, errors = "replace", timeout = 600); (ART / "test_off.log").write_text(q.stdout + q.stderr); [note(f"OLD WAY {PLAN['test_off']}: {l}") for l in q.stdout.splitlines() if l.startswith("RESULT")]; note(f"test the old way rc {q.returncode}"); R["test_off_rc"] = q.returncode
    if (W / "limit").exists():
        for c in PLAN["limit"]:
            t = time.time(); q = subprocess.run([str(W / "limit"), *map(str, c)], cwd = W, env = ENV, capture_output = True, text = True, errors = "replace", timeout = 120)
            for l in [l for l in q.stdout.splitlines() if l.startswith("LIMIT")] or ["LIMIT no line"]: note(f"{l} rc={q.returncode}")
            if q.returncode: note("  " + " | ".join(l for l in q.stderr.splitlines() if "lost" in l.lower())[:300])
    import hubpin; base = hubpin.start(); T = {"temporal_tiling": True}; WHERE = {}
    def fetch(model):
        out = {}; t = time.time()
        for k, (repo, n) in MODELS[model].items():
            p = W / "m" / repo.replace("/", "--") / n
            if not p.exists(): p.parent.mkdir(parents = True, exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(p), f"{base}/{repo}/resolve/main/{n}"], check = True, env = ENV)
            out[k] = p
        note(f"files of {model}: {sum(p.stat().st_size for p in out.values()) >> 20} MiB in {time.time() - t:.0f} s"); return out
    PIC = {}
    def picture(c):
        import numpy as np
        from PIL import Image
        n = c.get("px", 1024); r = {"name": c["name"], "size": f"{n}x{n}", "arm": c["arm"], "model": MODEL}; R["cells"].append(r); p = ART / f"{c['name']}.png"; t = time.time(); exe = W / c["arm"] / f"sd-cli{x}"
        try:
            q = subprocess.run([str(v) for v in [exe, *(y for k in M for y in ("--" + k, M[k])), "-p", "a red fox in the snow, morning light", "-W", n, "-H", n, "--steps", c["steps"], "--cfg-scale", c["cfg"], "--seed", 42, "--rng", "cpu", "--offload-to-cpu", "--diffusion-fa", *c.get("opts", ()), "-v", "-o", p]], env = {**ENV, **({} if WIN else {"LD_LIBRARY_PATH": str(exe.parent)})}, capture_output = True, text = True, errors = "replace", timeout = 900); g = q.stdout + q.stderr; (ART / f"{c['name']}.log").write_text(g, encoding = "utf-8")
            v = np.asarray(Image.open(p).convert("RGB")); r["sha"] = hashlib.sha256(v.tobytes()).hexdigest()[:16]; r["std"] = round(float(v.std()), 1); r["vulkan"] = "Vulkan0" in g; r["sampling_s"] = re.findall(r"sampling completed, taking ([\d.]+)s", g); r["decode_s"] = re.findall(r"decode_first_stage completed, taking ([\d.]+)s", g)
            if c.get("ref") in PIC: w = PIC[c["ref"]]; r["same"] = bool((v == w).all()); r["psnr"] = round(float(10 * np.log10(255 ** 2 / max(1e-9, ((v.astype(np.float32) - w) ** 2).mean()))), 2)
            else: PIC[c["name"]] = v
        except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        r["s"] = round(time.time() - t, 1); say(json.dumps(r)); save()
    def rss(s): import psutil; m = psutil.Process(s.q.pid).memory_info(); return (getattr(m, "private", 0) or m.rss) >> 20
    def keep_time():
        """How long the engine holds a finished clip: 60 s asked for against its own 600 s. RAM in MiB; the clip is fetched by cell() first."""
        import urllib.error
        for name, args in (("kept_600", ()), ("kept_60", ("--completed-ttl-seconds", "60"))):
            r = {"name": name, "size": "", "arm": "head", "model": MODEL, "args": args}; R["cells"].append(r)
            try:
                c = cell(name + "_clip", *PLAN["ttl"], None, short = True, arm = "head", args = args); assert not c.get("error"), c.get("error")
                j = re.findall(r"job_[0-9a-f]+_[0-9a-f]+", LAST[0])[0]; r["after_fetch"] = rss(srv); time.sleep(66); r["after_66s_idle"] = rss(srv)
                try: r["asked_again"] = srv.ask(f"jobs/{j}").get("status")
                except urllib.error.HTTPError as e: r["asked_again"] = f"HTTP {e.code}"
                time.sleep(1); r["after_asking"] = rss(srv)
            except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            say(json.dumps(r)); save()
    def previous_clip():
        """RAM of the engine while a second clip follows the first at once: does the first one leave after 60 s? Same two clips with the engine's own 600 s."""
        import psutil
        def anon(pid):
            if WIN: return psutil.Process(pid).memory_info().private / 2**20
            return sum(int(v) for v in re.findall(r"(?:RssAnon|RssShmem):\s+(\d+)", Path(f"/proc/{pid}/status").read_text())) / 1024
        for name, args in (("next_600", ()), ("next_60", ("--completed-ttl-seconds", "60")), ("next_60_b", ("--completed-ttl-seconds", "60")), ("next_600_b", ())):
            r = {"name": name, "size": "", "arm": "head", "model": MODEL, "args": args}; R["cells"].append(r); on = [True]; log = []
            def watch(pid):
                while on[0]:
                    try: log.append((time.time(), anon(pid)))
                    except Exception: return
                    time.sleep(0.25)
            try:
                c = cell(name + "_first", *PLAN["behind"], None, short = True, arm = "head", args = args); done = time.time(); assert not c.get("error"), c.get("error")
                th = threading.Thread(target = watch, args = (srv.q.pid,), daemon = True); th.start()
                d = cell(name + "_second", *PLAN["behind"], None, short = False, arm = "head", args = args, seed = 43); on[0] = False; assert not d.get("error"), d.get("error")
                w, h, n = PLAN["behind"]; at = lambda lo, hi: sorted(v for t, v in log if lo <= t - done < hi)
                mid = lambda v: round(v[len(v) // 2]) if v else None
                steps = [(round(t1 - done, 1), round(v1 - v0)) for (t0, v0), (t1, v1) in zip(log, log[1:]) if v0 - v1 > 0.6 * w * h * n * 3 / 2**20]
                r.update(clip_mib = round(w * h * n * 3 / 2**20), second_s = d["s"], before_60 = mid(at(52, 59)), after_60 = mid(at(62, 69)), falls = steps[:8], peak = round(max(v for _, v in log)))
                (ART / f"ram_{name}.json").write_text(json.dumps([(round(t - done, 2), round(v)) for t, v in log]))
            except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            on[0] = False; say(json.dumps(r)); save()
    for g in PLAN["groups"]:
        if (time.time() - T0) / 60 > a.budget: note(f"NOT RUN, no time: {g['model']}"); continue
        if srv: srv.end(); srv = None
        MODEL = g["model"]; WAN = MODEL.startswith("wan"); KEPT.clear()
        try: M = fetch(MODEL)
        except Exception as e: note(f"NOT RUN {MODEL}: {e}"); R["kit_error"] = R.get("kit_error", "") + f"{MODEL}: {e}"; continue
        for c in g["cells"]:
            if MODEL in ("zimage", "zbase", "klein4b"): picture(c)
            else: cell(c["name"], *c["size"], T if c.get("tiled") else None, short = c.get("short", False), ref = c.get("ref"), keep = c.get("keep", False), env = c.get("env", {}), arm = c["arm"], seed = c.get("seed", 42), args = tuple(c.get("args", ())), lora = c.get("lora"))
        if MODEL == "ltx" and PLAN.get("ttl"): keep_time()
        if MODEL == "ltx" and PLAN.get("behind"): previous_clip()
    try: R["dmesg"] = subprocess.run("dmesg 2>&1 | grep -i 'amdgpu\\|timeout\\|reset' | tail -12", shell = True, capture_output = True, text = True).stdout[-1800:]
    except Exception as e: R["dmesg"] = repr(e)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
if srv: srv.end()
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
