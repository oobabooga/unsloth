#!/usr/bin/env python3
"""Radeon 8060S (Linux): Qwen-Image GGUFs. PyTorch through Studio's routes, then one engine binary on Vulkan with and without cfg_token_norm, same start noise and same sigmas. --plan s (small), t (2512), e (Edit-2511)."""
import argparse, base64, hashlib, io, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r34m"; sys.path.insert(0, str(H)); os.environ.setdefault("HUBPIN_MIRROR", os.environ.get("HF_ENDPOINT", "")); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan", default = "s"); p.add_argument("--lim", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R34M_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r34m"; tmp.mkdir(parents = True, exist_ok = True); pw = "r34m-" + secrets.token_hex(8); O = out.parent / "r34m"; O.mkdir(exist_ok = True); ENG = tmp / "eng"; ENG.mkdir(exist_ok = True); be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
SIGN = "A small wooden notice board in a sunny garden, white painted text in three lines: FRESH EGGS / 3 DOLLARS A DOZEN / PLEASE RING THE BELL, two hens in the grass, photo"
BIRD = "A scarlet macaw and a blue macaw on a branch in front of bright yellow and magenta tropical flowers, hard sunlight, photo"
FACE = "Close portrait of an old fisherman with a grey beard and a dark green knitted cap, soft window light, wrinkles and skin pores visible, plain grey wall, photo"
T2I = dict(model_path = "unsloth/Qwen-Image-2512-GGUF", gguf_filename = "qwen-image-2512-Q4_K_M.gguf"); EDIT = dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q4_K_M.gguf")
# (name, prompt, seed, steps, side, photo)
TWELVE = ["A red bicycle leaning on a white brick wall beside a blue door, morning light, photo", "A bowl of ramen with a soft egg, spring onions and steam, dark wooden table, photo from above", "A lighthouse on black rocks in a storm, large waves, grey sky, photo", "A bookshop window at night with a neon sign that says OPEN LATE, wet pavement, photo",
          "A young woman with curly red hair and freckles laughing in a wheat field, evening sun, photo", "A watercolour painting of a small harbour with fishing boats, pale colours, paper texture", "A steam locomotive in a snowy mountain valley, white smoke, blue sky, photo", "A glass jar of orange marmalade with a handwritten label that says SEVILLE 2026, on a kitchen counter, photo",
          "A tabby cat asleep on a grey wool blanket, soft window light, close photo", "A flat vector illustration of a rocket above a purple planet, bold simple shapes", "A market stall with peppers, lemons and aubergines in wooden boxes, bright midday sun, photo", "A foggy pine forest with a narrow footbridge over a stream, muted colours, photo"]
MODEL, SHOTS = {"c": (T2I, [(f"c{i:02d}", q, 101 + i, 20, 512, None) for i, q in enumerate(TWELVE)]), "o": (T2I, [("old", BIRD, 11, 4, 512, None)]), "s": (T2I, [("small", BIRD, 11, 8, 512, None)]), "t": (T2I, [("sign", SIGN, 21, 20, 768, None), ("birds", BIRD, 22, 20, 768, None), ("face40", FACE, 23, 40, 768, None)]),
                "e": (EDIT, [("mug_red", "Change the mug to bright red and the text on the sign to CLOSED. Keep everything else the same.", 31, 20, 768, "mug.jpg"), ("fox_day", "Make it a bright summer day: green grass with small yellow flowers instead of snow. Keep the fox and the cabin.", 32, 20, 768, "fox.jpg")])}[a.plan]
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"; REV = "8bd307d8fbef241203659b6e569445c056b0c5c4"; built = {}; OLD = "master-982-0518b34-ua1f8282"


def sh(c, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = ENG, env = {**env, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 2400)
    if q.returncode: r["build_log"] = q.stdout[-6000:]; save(); raise RuntimeError(f"rc {q.returncode}: {c[:120]} {q.stdout[-1500:]}")


def build():
    t = time.time()
    if a.plan == "o":
        try: sh(f"curl -fsSL --retry 5 --retry-all-errors -o z.zip https://github.com/unslothai/stable-diffusion.cpp/releases/download/{OLD}/sd-{OLD}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip; python3 -m zipfile -e z.zip z; ln -s $(dirname $(find z -name sd-cli)) old; chmod +x old/sd-cli; ln -s old/sd-cli sd-cli"); built["ok"] = True
        except Exception as e: built["error"] = repr(e)[:1500]
        r["build"] = [round(time.time() - t), dict(built)]; save(); return
    try:
        S = ENG / "sdk/x86_64"
        sh(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {REV}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git apply {H}/measure.patch; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake")
        sh("cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DSD_VULKAN=ON; cmake --build build --target sd-cli; cp build/bin/sd-cli ..", PATH = f"{ENG}/b/bin:{S}/bin:" + env["PATH"], VULKAN_SDK = str(S)); built["ok"] = True
    except Exception as e: built["error"] = repr(e)[:1500]
    r["build"] = [round(time.time() - t), dict(built)]; save(); print("build", str(r["build"])[:300], flush = True)


def fetch(repo, f):
    hit = lambda: next(iter(sorted((tmp / "hf/hub" / ("models--" + repo.replace("/", "--"))).glob(f"snapshots/*/{f}"))), None)
    for i in range(3):
        if hit(): return hit()
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "25"], env = env, capture_output = True, text = True); print("fetch", f, q.returncode, round(time.time() - t), (q.stdout + q.stderr)[-200:] if q.returncode else "", flush = True)
    if hit(): return hit()
    raise RuntimeError(f"no file {f}")


NOISE = """import sys, torch
from diffusers.utils.torch_utils import randn_tensor
for a in sys.argv[2:]:
    seed, side = map(int, a.split("x")); g = torch.Generator(device = "cuda").manual_seed(seed)
    n = randn_tensor((1, 1, 16, side // 8, side // 8), generator = g, device = torch.device("cuda"), dtype = torch.bfloat16)
    n.float().cpu().numpy().astype("float32").tofile(f"{sys.argv[1]}/{seed}x{side}.f32"); print("noise", seed, side, round(n.float().mean().item(), 4), round(n.float().std().item(), 4), flush = True)
"""


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def keep(x, d):
    from PIL import Image
    im = Image.open(io.BytesIO(d)).convert("RGB"); x.update(size = im.size, px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); im.save(O / f"{x['name']}_{x['arm']}.png")


def torch_arm():
    from studio_client import StudioClient
    lp = tmp / "server.log"; uh = tmp / "user"; (uh / "studio").mkdir(parents = True, exist_ok = True); lines = lambda: lp.read_text(encoding = "utf-8", errors = "replace").splitlines()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        for i in range(3):
            t = time.time()
            try: c.images_load(timeout = 3000, poll = 0.5, engine = "diffusers", speed_mode = "off", **MODEL); break
            except Exception as ex:
                print("load failed", str(getattr(ex, "detail", ex))[:600], flush = True)
                if i == 2 or srv.poll() is not None: raise
                time.sleep(60)
        r["torch_load_s"] = round(time.time() - t, 1); r["torch_status"] = c.images_status(); print("LOAD", r["torch_load_s"], json.dumps(r["torch_status"])[:1500], flush = True); save()
        for name, prompt, seed, steps, px, photo in SHOTS:
            x = {"name": name, "arm": "torch"}; r["runs"].append(x); t = time.time()
            try:
                more = {"init_image": base64.b64encode((H / photo).read_bytes()).decode(), "workflow": "edit"} if photo else {}
                g = c.images_generate(prompt, timeout = 3000, width = px, height = px, steps = steps, guidance = 4.0, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **more)["images"][0]
                x["s"] = round(time.time() - t, 1); keep(x, c.images_file(g["id"])); x["recipe"] = {k: g.get(k) for k in ("steps", "guidance", "seed", "applied_flow_shift", "flow_shift", "width", "height")}
            except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
            print(json.dumps(x)[:900], flush = True); save()
    except Exception as ex: r["error"] = "torch: " + str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lines() if "assword" not in l and pw not in l]; (O / "server.log").write_text("\n".join(l[:600] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if r.get("error"): print("ERROR", r["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


def engine_arm(arm, shot):
    name, prompt, seed, steps, px, photo = shot; x = {"name": name, "arm": arm}; r["runs"].append(x); o = O / f"{name}_{arm}.raw.png"
    try:
        sig = [3.1 * t / (1 + 2.1 * t) for t in (1 - i * (1 - 1 / steps) / (steps - 1) for i in range(steps))] + [0.0]; q25 = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"
        cmd = [str(ENG / "sd-cli"), "--mode", "img_gen", "--diffusion-model", str(fetch(MODEL["model_path"], MODEL["gguf_filename"])), "--vae", str(fetch("Qwen/Qwen-Image", "vae/diffusion_pytorch_model.safetensors")), "--qwen2vl", str(fetch(q25, "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf")), "--prompt", prompt, "--width", str(px), "--height", str(px),
               "--steps", str(steps), "--cfg-scale", "4", "--sampling-method", "euler", "--sigmas", ",".join(repr(v) for v in sig), "--seed", str(seed), *([] if arm == "off2" else ["--diffusion-fa"]), "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0", "--output", str(o), "-v"]
        if photo: cmd += ["--llm_vision", str(fetch(q25, "mmproj-F16.gguf")), "--ref-image", str(H / photo), "--ref-image-args", "vlm_size=147456"]
        if arm == "on": cmd += ["--extra-sample-args", "cfg_token_norm=true"]
        t = time.time(); q = subprocess.run(cmd, env = {**env, "SD_NOISE_FILE": str(tmp / f"{seed}x{px}.f32"), "LD_LIBRARY_PATH": str(ENG / ("old" if a.plan == "o" else "sdk/x86_64/lib")) + ":" + env.get("LD_LIBRARY_PATH", "")}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 3000); log = q.stdout; (O / f"{name}_{arm}.log").write_text(log[-90000:], encoding = "utf-8")
        us = [int(v) for v in re.findall(r"rule_us (\d+)", log)]; x["warn"] = [l[:200] for l in log.splitlines() if "[W]" in l or "[E]" in l][:12]; x.update(s = round(time.time() - t, 1), rc = q.returncode, option = "guidance keeps the length of every token" in log, noise = "start noise from a file" in log, ratio = [float(v) for v in re.findall(r"length ratio ([0-9.]+)", log)], rule_ms = round(sum(us) / max(len(us), 1) / 1000, 3), step = re.findall(r"([0-9.]+(?:s/it|it/s))", log)[-1:], sample_s = [float(v) for v in re.findall(r"sampling completed, taking ([0-9.]+)s", log)])
        if o.exists(): keep(x, o.read_bytes()); o.unlink()
        else: x["error"] = log[-900:]
    except Exception as ex: x["error"] = repr(ex)[:900]
    print(json.dumps(x)[:900], flush = True); save()


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    B = threading.Thread(target = build, daemon = True); B.start(); (tmp / "noise.py").write_text(NOISE)
    q = subprocess.run([sys.executable, str(tmp / "noise.py"), str(tmp), *[f"{s[2]}x{s[4]}" for s in SHOTS]], env = env, capture_output = True, text = True); r["noise"] = (q.stdout + q.stderr[-500:]).strip(); print(r["noise"], flush = True); assert not q.returncode, "no noise"
    if a.plan != "o": torch_arm()
    B.join()
    if not built.get("ok"): r["error"] = str(r.get("error") or "") + " not built"
    else:
        for i, s in enumerate(SHOTS):
            for arm in ((("off", "on") if i % 2 == 0 else ("on", "off")) + (("off2",) if a.plan == "c" else ())):
                if (time.time() - T0) / 60 > a.lim: r["cut"] = f"{s[0]} {arm}"; break
                engine_arm(arm, s)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
