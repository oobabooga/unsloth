#!/usr/bin/env python3
"""Photos edited through POST /v1/images/edits by the openai Python client over a real socket: no size, a size, a mask, two photos, a stream. FLUX.2 klein 4B on the card."""
import argparse, base64, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "g5edits"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
FAKE = os.environ.get("G5_FAKE") == "1"
out = Path(a.out).resolve(); R = {"state": a.state, "answers": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "g5edits_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "g5edits_", dir = shared.parent)); ART = out.parent / f"g5edits_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
if not FAKE:
    import hubpin
    os.environ["HF_ENDPOINT"] = hubpin.start()
os.environ.update(HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
B = Path(a.checkout).resolve() / "studio" / "backend"; sys.path.insert(0, str(B)); os.chdir(B)
REPO, FILE = "black-forest-labs/FLUX.2-klein-4B", "flux-2-klein-4b.safetensors"
try:
    import importlib.util, subprocess
    need = [m for m, x in (("pytest", "pytest"), ("openai", "openai==3.77.0")) if importlib.util.find_spec(m) is None]; need = [{"openai": "openai==3.77.0"}.get(m, m) for m in need]; R["installed"] = need
    if need and os.environ.get("GITHUB_ACTIONS") != "true": raise SystemExit(f"missing here, and only a CI machine installs: {need}")
    if need:
        for c in ([sys.executable, "-m", "pip", "install", "-q", *need], ["uv", "pip", "install", "-q", "--python", sys.executable, *need]):
            try:
                if subprocess.run(c, timeout = 300).returncode == 0: break
            except OSError as e: print(c[0], e, flush = True)
        importlib.invalidate_caches()
    import pytest
    from fastapi import FastAPI
    from PIL import Image
    if not FAKE:
        import torch, unsloth, diffusers, transformers
        R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, transformers = transformers.__version__, card = torch.cuda.get_device_name(0))
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from core.inference import diffusion as d, diffusion_engine_router, image_gallery
    from routes import inference as routes
    from utils.api_errors import install_api_error_handlers
    R["own_tree"] = str(B) in os.path.realpath(routes.__file__); mp = pytest.MonkeyPatch(); b = d.DiffusionBackend(); t = time.time()
    if FAKE:
        import dataclasses, types
        from core.inference.diffusion_families import detect_family
        class Fake:
            is_loaded = True
            last = None
            def status(self): return {"loaded": True, "repo_id": REPO, "base_repo": REPO, "family": "flux.2-klein", "workflows": ["txt2img", "reference", "inpaint"]}
            def generate(self, prompt = None, width = None, height = None, workflow = None, **k): w, h = (width, height) if width else (832, 1248); return {"images": [Image.new("RGB", (w, h), (90, 120, 40))], "seed": 7, "seeds": [7], "repo_id": REPO, "workflow": workflow or "txt2img"}
        b = Fake()
    else:
        from huggingface_hub import hf_hub_download
        f = os.path.realpath(hf_hub_download(REPO, FILE, token = False)); (W / "klein").mkdir(); os.link(f, W / "klein" / "klein.safetensors")  # Studio refuses a link that leaves the folder
        b.begin_load(str(W / "klein"), gguf_filename = "klein.safetensors", model_kind = "single_file", family_override = "flux.2-klein", base_repo = REPO)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error))
            if time.time() - t > 1500: raise TimeoutError(str(b.status())[:600])
            time.sleep(0.5)
    R["load_s"] = round(time.time() - t, 1); save(); mp.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: b)

    app = FastAPI(); install_api_error_handlers(app); app.include_router(routes.router, prefix = "/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    import openai, socket, threading, uvicorn
    R["openai"] = openai.__version__; sock = socket.socket(); sock.bind(("127.0.0.1", 0)); server = uvicorn.Server(uvicorn.Config(app, log_level = "warning")); threading.Thread(target = server.run, kwargs = {"sockets": [sock]}, daemon = True).start()
    http = openai.OpenAI(api_key = "k", base_url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1", max_retries = 0, timeout = 900)

    def ask(name, call):
        t = time.time(); x = R["answers"][name] = {}
        try: got = call(); x["status"] = 200
        except openai.APIStatusError as e: got = None; x.update(status = e.status_code, refused = str(e.body)[:400])
        x["s"] = round(time.time() - t, 1)
        if got is not None:
            if not hasattr(got, "data"): ev = list(got); x["events"] = [e.type for e in ev]; x["s"] = round(time.time() - t, 1); items = [ev[-1]]; x["said"] = ev[-1].size
            else: items = got.data
            for i, item in enumerate(items):
                im = Image.open(io.BytesIO(base64.b64decode(item.b64_json))).convert("RGB"); im.save(ART / (f"{name}.png" if i == 0 else f"{name}_{i}.png"))
                if i == 0: x.update(size = list(im.size), sha = hashlib.sha256(im.tobytes()).hexdigest()[:16], n = len(items))
        print(name, json.dumps(x), flush = True); save(); return x

    import numpy as np; arr = lambda n: np.asarray(Image.open(ART / n).convert("RGB")).astype(int); seed = {"extra_body": {"seed": 7}}; M = {"model": "gpt-image-1.5"}
    ask("photo", lambda: http.images.generate(**M, prompt = "a red enamel teapot and two lemons on a wooden table by a window, tall narrow framing, soft morning light, photo", extra_body = {"seed": 7, "width": 832, "height": 1248}))
    ask("cup", lambda: http.images.generate(**M, prompt = "a small green ceramic cup with white dots on a plain grey background, photo", size = "768x768", **seed))
    one = lambda: open(ART / "photo.png", "rb"); two = lambda: open(ART / "cup.png", "rb"); blue = {**M, "prompt": "turn the teapot cobalt blue, keep everything else the same", **seed}
    ask("edit", lambda: http.images.edit(image = one(), **blue)); ask("edit_sized", lambda: http.images.edit(image = one(), size = "768x768", **blue))
    m = Image.new("RGBA", (832, 1248), (0, 0, 0, 255)); m.paste((0, 0, 0, 0), (0, 0, 832, 600)); m.save(ART / "mask.png")
    x = ask("masked", lambda: http.images.edit(image = one(), mask = open(ART / "mask.png", "rb"), **{**blue, "prompt": "a window with a night sky and a full moon behind it, photo"}))
    if x.get("size") == [832, 1248]: d = abs(arr("masked.png") - arr("photo.png")); x.update(changed_inside = round(float(d[:560].mean()), 2), changed_outside = round(float(d[700:].mean()), 2))
    ask("two_photos", lambda: http.images.edit(image = [one(), two()], **{**blue, "prompt": "put the green cup with white dots from the second image on the table, to the left of the red teapot in the first image"}))
    ask("streamed", lambda: http.images.edit(image = one(), stream = True, **blue))
    ask("edit_again", lambda: http.images.edit(image = one(), **blue))
    ask("not_a_photo", lambda: http.images.edit(image = ("x.png", b"hello"), **blue))
    photo = (ART / "photo.png").read_bytes()
    ask("to_generations", lambda: http.images.generate(**M, prompt = blue["prompt"], size = "256x256", extra_body = {"seed": 7, "image": "data:image/png;base64," + base64.b64encode(photo).decode()})); save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
os.chdir("/"); shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
