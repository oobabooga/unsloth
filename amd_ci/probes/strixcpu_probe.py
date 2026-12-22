#!/usr/bin/env python3
"""stable-diffusion.cpp CPU engine on a 16-core Zen 5: packed F16 kernel off / on, repacked against tiled Q4_K, all logical CPUs against one thread per core. CPU only, base state only."""
import argparse, hashlib, json, os, subprocess, sys, tarfile, traceback, urllib.request
from pathlib import Path
ME = Path(__file__).resolve().parent; SHA = "72205d86252d029d72924f2b59c0d8b1ad8498abadd7b7986c10d41e9af42f9b"
def get(u, p):
    if not p.exists(): urllib.request.urlretrieve(u, str(p) + ".part"); os.replace(str(p) + ".part", p)
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state}
    if a.state != "base": rec["note"] = "all work is in the base state"; out.write_text(json.dumps(rec)); return 0
    W = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "strixcpu"; W.mkdir(parents=True, exist_ok=True); M = W / "m"; M.mkdir(exist_ok=True)
    try:
        k = W / "cpukit.tgz"; get("https://github.com/danielhanchen/sd-cpp-staging/releases/download/win5-test/cpukit.tgz", k); assert hashlib.sha256(k.read_bytes()).hexdigest() == SHA
        kit = W / "kit"; kit.mkdir(exist_ok=True); tarfile.open(k).extractall(kit, filter="data"); kit = next(x.parent for x in kit.rglob("bin") if x.is_dir()); H = "https://huggingface.co/"
        for u in ("Comfy-Org/stable-diffusion-v1-5-archive/resolve/main/v1-5-pruned-emaonly-fp16.safetensors", "unsloth/flux-3-image-klein-GGUF/resolve/main/flux-3-image-klein-Q4_K_M.gguf", "unsloth/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3-VL-4B-Instruct-Q8_0.gguf", "unsloth/flux-3-image-klein-FP8/resolve/main/vae/diffusion_pytorch_model.safetensors"): get(H + u, M / u.split("/")[-1])
        r = subprocess.run([sys.executable, "-u", str(ME / "bench_cpu.py"), str(kit), str(M), str(out.parent / "strix")], env=dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, ROUNDS="3", LIMIT_MIN="35"), capture_output=True, text=True, errors="replace")
        (out.parent / "strix_bench.log").write_text(r.stdout + r.stderr); print(r.stdout[-6000:], r.stderr[-2000:], flush=True); rec["rc"] = r.returncode; rec["sum"] = [x for x in r.stdout.splitlines() if x.startswith(("Z SUM", "Z TOP", "Z THREADS", "Z NOTE", "Z ALLDONE"))]
        if r.returncode: rec["error"] = (r.stdout + r.stderr)[-1500:]
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    out.write_text(json.dumps(rec, indent=1)); return 0
sys.exit(main())
