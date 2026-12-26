"""r28o_bench.py OUT PLAN ARM=DIR ... : pictures on the processor through sd-server, one server per run. PLAN item = model:steps:pictures:ORDER, "w" models are warmed with a 1-step picture first."""
import base64, hashlib, io, json, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download as dl
from PIL import Image
out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True); plan = sys.argv[2].split(","); arms = dict(x.split("=", 1) for x in sys.argv[3:])
M = {"klein3": (("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q6_K.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), []),
     "zimage": (("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/FLUX.1-schnell", "ae.safetensors"), []),
     "klein4b": (("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf"), ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/FLUX.2-dev", "vae/diffusion_pytorch_model.safetensors"), ["--vae-format", "flux2"])}
P = ["a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light",
     "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"]
if arms.get("fetch"):
    for item in plan:
        for r, f in M[item.split(":")[0]][:3]: t = time.time(); print("FETCH", f, os.path.getsize(dl(r, f)) >> 20, "MiB", round(time.time() - t), "s", flush=True)
    sys.exit()
def run(model, arm, tag, steps, n):
    a, l, v, x = M[model]; a, l, v = dl(*a), dl(*l), dl(*v); k = socket.socket(); k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]; k.close(); lf = out / f"{model}_{tag}_{arm}.log"; t0 = time.time()
    d = Path(arms[arm]).resolve(); exe = next(p for p in (d / "sd-server.exe", d / "sd-server") if p.exists())
    p = subprocess.Popen([str(exe), "--diffusion-model", a, "--vae", v, "--llm", l, *x, "--listen-ip", "127.0.0.1", "--listen-port", str(port), "--threads", os.environ.get("THREADS", "16"), "--mmap", "-v"], stdout=open(lf, "w"), stderr=subprocess.STDOUT, cwd=out)
    def call(path, body=None):
        q = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=60) as r: return json.loads(r.read())
    try:
        while True:
            try: call("/sdcpp/v1/capabilities"); break
            except OSError:
                if p.poll() is not None or time.time() - t0 > 300: raise RuntimeError("server did not start: " + lf.read_text(errors="replace")[-1500:])
                time.sleep(.2)
        load = time.time() - t0; pics = []
        for i in range(n):
            n0 = lf.stat().st_size; t = time.time(); j = call("/sdcpp/v1/img_gen", {"prompt": P[i], "negative_prompt": "", "width": 512, "height": 512, "batch_count": 1, "output_format": "png", "seed": 42 + i, "sample_params": {"sample_steps": steps, "guidance": {"txt_cfg": 1.0}}})
            while (q := call(f"/sdcpp/v1/jobs/{j['id']}"))["status"] not in ("completed", "failed", "cancelled"): time.sleep(.1)
            w = time.time() - t
            if q["status"] != "completed": raise RuntimeError(json.dumps(q)[:500])
            b = base64.b64decode(q["result"]["images"][0]["b64_json"]); (out / f"{model}_{tag}_{arm}_{i}.png").write_bytes(b); time.sleep(.3)
            with open(lf, "rb") as f: f.seek(n0); s = f.read().decode(errors="replace")
            g = lambda r: round(sum(float(v) / (1000 if u == "ms" else 1) for v, u in re.findall(r + r" completed, taking ([\d.]+) ?(m?s)", s)), 3)
            pics.append(dict(whole=round(w, 2), steps=g("sampling"), prompt=g("get_learned_condition"), decode=g("decode_first_stage"), sha=hashlib.sha256(Image.open(io.BytesIO(b)).convert("RGB").tobytes()).hexdigest()[:12]))
        s = lf.read_text(errors="replace"); dll = re.findall(r"loaded CPU backend from (.+)", s); ver = re.findall(r"version (master\S+?),", s); kern = re.findall(r"repack tensor \S+ with (\w+)", s)
        print("REC", json.dumps(dict(model=model, arm=arm, tag=tag, steps=steps, load=round(load, 1), dll=re.split(r"[\\/]", dll[-1].strip())[-1] if dll else None, version=ver[-1] if ver else None, repack=len(kern), pics=pics)), flush=True)
    finally: p.kill(); p.wait()
for item in plan:
    m, steps, n, order = item.split(":")
    for a in sorted(set(order)): run(m, a, "warm", 1, 1)
    for i, a in enumerate(order): run(m, a, f"r{i}", int(steps), int(n))
print("DONE")
