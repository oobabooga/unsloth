#!/usr/bin/env python3
"""Does the padding of an LTX-2.5 prompt reach the prompt's words? Text encoder output of two engine libraries on Vulkan and on the processor, words and padding apart."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r37a"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
PLAN = json.loads((H / "plan.json").read_text()); out = Path(a.out).resolve(); R = {"state": a.state, "arms": {}, "sum": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "r37a"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "r37a"; ART.mkdir(exist_ok = True)
def note(x): R["sum"].append(x); print(f"[{time.time() - T0:5.0f}s]", x, flush = True); save()
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
sha = lambda b: hashlib.sha256(b).hexdigest()
try:
    subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); subprocess.run([str(W / "v/bin/python"), "-m", "pip", "-q", "install", "numpy", "av", "zstandard"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    import av, numpy as np, zstandard as Z
    z = W / "base.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), PLAN["base"][0]], check = True); assert sha(z.read_bytes()) == PLAN["base"][1]
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            if not i.is_dir(): q = W / "released" / Path(i.filename).name; q.parent.mkdir(exist_ok = True); q.write_bytes(f.read(i)); q.chmod(0o755)
    L = "libstable-diffusion.so"; old = (W / "released" / L).read_bytes()
    for arm, s in PLAN["libs"].items():
        shutil.copytree(W / "released", W / arm); d = Z.ZstdCompressionDict(old, dict_type = Z.DICT_TYPE_RAWCONTENT)
        new = Z.ZstdDecompressor(dict_data = d, max_window_size = 1 << 30).decompressobj().decompress((H / f"{arm}.zst").read_bytes()); assert sha(new) == s, arm; (W / arm / L).write_bytes(new)
    import hubpin; base = hubpin.start(); M = {}
    for k, n in {"dit": "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "avae": "vae/ltx-2.5-audio-vae-bf16.safetensors", "llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "up": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}.items():
        M[k] = W / "m" / Path(n).name; M[k].parent.mkdir(exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(M[k]), f"{base}/unsloth/LTX-2.5-GGUF/resolve/main/{n}"], check = True, env = ENV)
    note("files ready"); D = {}
    def arm(name, lib, args = (), env = {}):
        t = time.time(); f = W / f"{name}.avi"; d = W / f"dump_{name}"
        cmd = [W / lib / "sd-cli", "--mode", "vid_gen", "--diffusion-model", M["dit"], "--vae", M["vae"], "--audio-vae", M["avae"], "--llm", M["llm"], "--prompt", PLAN["prompt"], "--cfg-scale", 1, "--width", 384, "--height", 256, "--rng", "cpu", "--fps", 24, "--video-frames", 25, "--steps", 2, "--sampling-method", "euler", "--sigmas", "1.0,0.909375,0.0", "--hires", "--hires-upscalers-dir", M["up"].parent, "--hires-upscaler", M["up"].stem, "--hires-sigmas", "0.85,0.0", "--seed", 42, "--lossless-video", "--output", f, "-v", *args]
        r = R["arms"][name] = {"lib": lib, "args": list(args), "env": env}
        try:
            q = subprocess.run([str(x) for x in cmd], env = {**ENV, "LD_LIBRARY_PATH": str(W / lib), "R37A_DUMP": str(d), **env}, capture_output = True, text = True, errors = "replace", timeout = 600); g = q.stdout + q.stderr; (ART / f"{name}.log").write_text(g); r["rc"] = q.returncode
            r["lines"] = [l[:220] for l in g.splitlines() if re.search(r"R37A|flash attention|text encoder|get_learned_condition completed|\[E\]", l)][:12]
            if f.exists() and f.stat().st_size:
                h = hashlib.sha256()
                with av.open(str(f)) as c:
                    for x in c.decode(video = 0): h.update(x.to_ndarray(format = "rgb24").tobytes())
                r["clip"] = h.hexdigest()[:16]
            if lib != "released":
                n = int(re.search(r"R37A all .*words (\d+)", g)[1]); x = np.fromfile(f"{d}.all", np.float32).reshape(1024, 49, 3840); y = np.fromfile(f"{d}.projected", np.float32).reshape(n, -1)
                D[name] = (x[-n:].astype(np.float64), y.astype(np.float64)); r.update(words = n, words_sha = sha(x[-n:].tobytes())[:16], padding_sha = sha(x[:-n].tobytes())[:16], projected_sha = sha(y.tobytes())[:16], finite = bool(np.isfinite(x).all()), padding_max = float(np.abs(x[:-n]).max()), words_max = float(np.abs(x[-n:]).max()))
                for q_ in (f"{d}.all", f"{d}.projected"): os.remove(q_)
        except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        r["s"] = round(time.time() - t, 1); note(f"{name}: " + json.dumps({k: v for k, v in r.items() if k not in ("lines",)})[:500])
    OFF, CPU, OTHER = ("--flash-attn", "off"), ("--flash-attn", "off", "--clip-on-cpu"), {"R37A_PADDING_ID": PLAN["other_id"]}
    arm("released_off", "released", OFF)
    arm("cpu_old", "old", CPU); arm("cpu_fix", "fix", CPU); arm("cpu_old_otherpad", "old", CPU, OTHER)
    arm("vk_off_old", "old", OFF); arm("vk_off_fix", "fix", OFF); arm("vk_off_old_otherpad", "old", OFF, OTHER); arm("vk_off_old_again", "old", OFF)
    arm("vk_on_old", "old"); arm("vk_on_fix", "fix"); arm("vk_on_old_otherpad", "old", (), OTHER)
    def far(x, y): return {"rel": float(np.linalg.norm(x - y) / np.linalg.norm(y)), "worst_word": float((np.linalg.norm(x - y, axis = -1) / np.maximum(np.linalg.norm(y, axis = -1), 1e-12)).max()), "first_state": next((int(i) for i in range(x.shape[1]) if x.ndim == 3 and (x[:, i] != y[:, i]).any()), None)}
    R["pairs"] = {}
    for u, v in [(n, "cpu_old") for n in D if n != "cpu_old"] + [("vk_off_fix", "vk_off_old"), ("vk_off_old_otherpad", "vk_off_old"), ("vk_off_old_again", "vk_off_old"), ("vk_on_fix", "vk_on_old"), ("vk_on_old_otherpad", "vk_on_old")]:
        if u in D and v in D: R["pairs"][f"{u} | {v}"] = {"words": far(D[u][0], D[v][0]), "projected": far(D[u][1], D[v][1])}; note(f"{u} against {v}: " + json.dumps(R["pairs"][f"{u} | {v}"]))
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
