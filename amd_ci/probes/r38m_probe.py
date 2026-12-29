#!/usr/bin/env python3
"""A photo edited through POST /v1/images/edits, as an app sends it: a form, no size; then with a mask. FLUX.2 klein 4B on the card."""
import argparse, base64, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r38m"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
FAKE = os.environ.get("R38M_FAKE") == "1"
out = Path(a.out).resolve(); R = {"state": a.state, "answers": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r38m_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r38m_", dir = shared.parent)); ART = out.parent / f"r38m_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
if not FAKE:
    import hubpin
    os.environ["HF_ENDPOINT"] = hubpin.start()
os.environ.update(HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
B = Path(a.checkout).resolve() / "studio" / "backend"; sys.path.insert(0, str(B)); os.chdir(B)
REPO, FILE = "black-forest-labs/FLUX.2-klein-4B", "flux-2-klein-4b.safetensors"
try:
    import importlib.util, subprocess
    need = [m for m, x in (("pytest", "pytest"), ("fastmcp", "fastmcp>=4.1.5,<5")) if importlib.util.find_spec(m) is None]; need = [{"fastmcp": "fastmcp>=4.1.5,<5"}.get(m, m) for m in need]; R["installed"] = need
    if need:
        # the test helper that speaks MCP imports it; Studio's own installation has none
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
    import fastmcp
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from core.inference import diffusion as d, diffusion_engine_router, image_gallery
    from routes import inference as routes
    from fastapi.testclient import TestClient
    from utils.api_errors import install_api_error_handlers
    R["fastmcp"] = fastmcp.__version__; R["own_tree"] = str(B) in os.path.realpath(routes.__file__); mp = pytest.MonkeyPatch(); b = d.DiffusionBackend(); t = time.time()
    if FAKE:
        import dataclasses, types
        from core.inference.diffusion_families import detect_family
        class Fake:
            is_loaded = True
            last = None
            def status(self): return {"loaded": True, "repo_id": REPO, "base_repo": REPO, "family": "flux.2-klein", "workflows": ["txt2img", "reference", "inpaint"]}
            def generate(self, prompt = None, width = None, height = None, workflow = None, **k): w, h = (width, height) if width else (832, 1248); return {"images": [Image.new("RGB", (w, h), (90, 120, 40))], "seed": 7, "seeds": [7], "repo_id": REPO, "workflow": workflow or "txt2img"}
        (W / "klein").mkdir(); (W / "x").write_bytes(b"x"); os.link(W / "x", W / "klein" / "klein.safetensors")
        print("validate", b.validate_load_request(str(W / "klein"), gguf_filename = "klein.safetensors", model_kind = "single_file", family_override = "flux.2-klein", base_repo = REPO).name, flush = True); b = Fake()
    else:
        from huggingface_hub import hf_hub_download
        f = os.path.realpath(hf_hub_download(REPO, FILE, token = False)); (W / "klein").mkdir(); os.link(f, W / "klein" / "klein.safetensors")  # Studio refuses a link that leaves the folder
        b.begin_load(str(W / "klein"), gguf_filename = "klein.safetensors", model_kind = "single_file", family_override = "flux.2-klein", base_repo = REPO)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error))
            if time.time() - t > 1500: raise TimeoutError(str(b.status())[:600])
            time.sleep(0.5)
    R["load_s"] = round(time.time() - t, 1); save(); mp.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: b)

    app = FastAPI(); install_api_error_handlers(app); app.include_router(routes.router, prefix = "/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; http = TestClient(app, raise_server_exceptions = False)

    def ask(name, path, **kw):
        t = time.time(); r = http.post(path, **kw); x = R["answers"][name] = {"s": round(time.time() - t, 1), "status": r.status_code}
        if r.status_code != 200: x["refused"] = r.text[:400]
        else: im = Image.open(io.BytesIO(base64.b64decode(r.json()["data"][0]["b64_json"]))).convert("RGB"); im.save(ART / f"{name}.png"); x.update(size = list(im.size), sha = hashlib.sha256(im.tobytes()).hexdigest()[:16])
        print(name, json.dumps(x), flush = True); save(); return x

    G, E = "/v1/images/generations", "/v1/images/edits"; common = {"seed": "7", "response_format": "b64_json"}
    ask("photo", G, json = {"prompt": "a red enamel teapot and two lemons on a wooden table by a window, tall narrow framing, soft morning light, photo", "size": "832x1248", "seed": 7, "response_format": "b64_json"})
    photo = (ART / "photo.png").read_bytes(); one = ("image", ("photo.png", photo, "image/png")); P = {"prompt": "turn the teapot cobalt blue, keep everything else the same", "model": "flux2-klein", "n": "1", **common}
    ask("edit", E, data = P, files = [one]); ask("edit_sized", E, data = {**P, "size": "768x768"}, files = [one])
    m = Image.new("RGBA", (832, 1248), (0, 0, 0, 255)); m.paste((0, 0, 0, 0), (0, 0, 832, 600)); buf = io.BytesIO(); m.save(buf, format = "PNG")
    x = ask("masked", E, data = {**P, "prompt": "a window with a night sky and a full moon behind it, photo"}, files = [one, ("mask", ("mask.png", buf.getvalue(), "image/png"))])
    if x.get("size") == [832, 1248]:
        import numpy as np; d = abs(np.asarray(Image.open(ART / "masked.png")).astype(int) - np.asarray(Image.open(ART / "photo.png").convert("RGB")).astype(int)); x.update(changed_inside = round(float(d[:560].mean()), 2), changed_outside = round(float(d[700:].mean()), 2))
    ask("to_generations", G, json = {"prompt": P["prompt"], "image": "data:image/png;base64," + base64.b64encode(photo).decode(), "seed": 7, "response_format": "b64_json", "size": "256x256"}); save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
os.chdir("/"); shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
