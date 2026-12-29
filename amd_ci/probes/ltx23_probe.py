#!/usr/bin/env python3
"""One LTX-2.3 clip on Vulkan: released engine and next build with Q2_K, next build with Q4_K_M."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "ltx23"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
PLAN = json.loads((H / "plan.json").read_text()); out = Path(a.out).resolve(); R = {"state": a.state, "arms": {}, "sum": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "ltx23"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "ltx23"; ART.mkdir(exist_ok = True)
def note(x): R["sum"].append(x); print(f"[{time.time() - T0:5.0f}s]", x, flush = True); save()
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
sha = lambda b: hashlib.sha256(b).hexdigest()
try:
    subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); subprocess.run([str(W / "v/bin/python"), "-m", "pip", "-q", "install", "numpy", "av", "zstandard", "pillow"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    import av, numpy as np, zstandard as Z
    z = W / "base.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), PLAN["base"][0]], check = True); assert sha(z.read_bytes()) == PLAN["base"][1]
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            if not i.is_dir(): q = W / "released" / Path(i.filename).name; q.parent.mkdir(exist_ok = True); q.write_bytes(f.read(i)); q.chmod(0o755)
    L = "libstable-diffusion.so"; old = (W / "released" / L).read_bytes()
    for arm, s in PLAN["libs"].items():
        shutil.copytree(W / "released", W / arm); d = Z.ZstdCompressionDict(old, dict_type = Z.DICT_TYPE_RAWCONTENT)
        new = Z.ZstdDecompressor(dict_data = d, max_window_size = 1 << 30).decompressobj().decompress((H / f"{arm}.zst").read_bytes()); assert sha(new) == s, arm; (W / arm / L).write_bytes(new)
    import hubpin; base = hubpin.start(); M = W / "m"; M.mkdir()
    def get(r, n): subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(M / Path(n).name), f"{base}/unsloth/{r}/resolve/main/{n}"], check = True, env = ENV)
    S = "ltx-2.3-22b-distilled"
    for r, n in (("LTX-2.3-GGUF", f"distilled/{S}-Q2_K.gguf"), ("gemma-3-12b-it-qat-GGUF", "gemma-3-12b-it-qat-UD-Q4_K_XL.gguf"), ("LTX-2.3-GGUF", f"text_encoders/{S}_embeddings_connectors.safetensors"), ("LTX-2.3-GGUF", f"vae/{S}_video_vae.safetensors"), ("LTX-2.3-GGUF", f"vae/{S}_audio_vae.safetensors")): get(r, n)
    note("files ready")
    def arm(name, lib, quant, seed):
        t = time.time(); f = W / f"{name}.avi"; cmd = [x.replace("@CLI", str(W / lib / "sd-cli")).replace("@OUT", str(f)).replace("@D", str(M)).replace("distilled-Q2_K.gguf", f"distilled-{quant}.gguf") for x in PLAN["argv"]] + ["--offload-to-cpu", "--vae-tiling", "--temporal-tiling"]; cmd[cmd.index("--seed") + 1] = str(seed)
        r = R["arms"][name] = {"lib": lib, "quant": quant, "seed": seed}
        try:
            q = subprocess.run(cmd, env = {**ENV, "LD_LIBRARY_PATH": str(W / lib)}, capture_output = True, text = True, errors = "replace", timeout = 600); g = q.stdout + q.stderr; (ART / f"{name}.log").write_text(g); r["rc"] = q.returncode
            r["lines"] = [l[:200] for l in g.splitlines() if re.search(r"flash attention|get_learned_condition completed|generating latent video completed|decode_first_stage completed|\[E\]|ggml_vulkan: \d", l)][:12]
            with av.open(str(f)) as c: v = [x.to_ndarray(format = "rgb24") for x in c.decode(video = 0)]
            r["frames"] = len(v); r["clip"] = sha(np.stack(v).tobytes())[:16]; r["mean"] = [round(float(x.mean()), 1) for x in v[::6]]; r["spread"] = [round(float(x.std()), 1) for x in v[::6]]
            for i in (0, 6, 12, 18, 24): av.VideoFrame.from_ndarray(v[i], format = "rgb24").to_image().save(ART / f"{name}_{i:02d}.png")
            R["clips"] = R.get("clips", 0) + 1
        except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        r["s"] = round(time.time() - t, 1); note(f"{name}: " + json.dumps({k: v for k, v in r.items() if k != "lines"})[:500])
    for seed in (5, 6): arm(f"old_q2_s{seed}", "released", "Q2_K", seed); arm(f"new_q2_s{seed}", "new", "Q2_K", seed)
    get("LTX-2.3-GGUF", f"distilled/{S}-Q4_K_M.gguf"); note("Q4_K_M ready")
    for seed in (5, 6): arm(f"new_q4_s{seed}", "new", "Q4_K_M", seed)
    if R.get("clips") != 6: raise RuntimeError(f"only {R.get('clips', 0)} of 6 clips")
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
