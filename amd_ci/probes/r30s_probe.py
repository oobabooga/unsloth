#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes. --cells tiny: a small random model, prefixed against published names. --cells full: the real files."""
import argparse, base64, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r30s"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--cells", default = "tiny")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "cells": {}}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r30s"; tmp.mkdir(parents = True, exist_ok = True); pw = "r30s-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
ORG = "".join(("Com", "fy", "-Org")); HIDE = re.compile("com" + "fy", re.I); hide = lambda s: HIDE.sub("*", str(s))
PRE = ("text_encoder/*", "text_encoder_2/*", "tokenizer/*", "processor/*", "vae/*", "scheduler/*", "*.json", "transformer/config.json")
PROMPTS = ["A red wooden rowing boat on a calm mountain lake at sunrise, mist over the water, pine forest behind it, photo.",
           "A shop window with a hand-painted sign that says OPEN DAILY above a row of fresh bread loaves, warm evening light.",
           "An orange tabby cat asleep on a stack of old books beside a rainy window, soft light, shallow depth of field."]
FIGURE = "Flat cel-shaded cartoon drawing of an invented young woman with short teal hair and a green jacket, upper body, plain light background, bold outlines."
EDIT = "Turn this drawing into a realistic photo, keep the pose, the hair colour and the clothes."


class Server:
    def __init__(self, arm, be, look = None):
        from studio_client import StudioClient
        self.arm, self.lp = arm, tmp / f"server_{arm}.log"
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        self.uh = tmp / f"user_{arm}_{port}"; (self.uh / "studio").mkdir(parents = True, exist_ok = True)
        e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be) + (os.pathsep + str(Path(__file__).resolve().with_name("r30s") / "look") if look else ""), HALF_LOOK = look or "", HALF_OUT = str(out.with_name(f"half_{arm}.json")), HOME = str(self.uh), XDG_CACHE_HOME = str(self.uh / ".cache"), UNSLOTH_STUDIO_HOME = str(self.uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw)
        self.p = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(self.lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        self.c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if self.p.poll() is not None: raise RuntimeError(f"server exited {self.p.returncode}: " + self.lp.read_text(errors = "replace")[-600:])
            try: self.c.health(); break
            except Exception: time.sleep(0.25)
        self.c.login()

    def stop(self):
        try: os.killpg(self.p.pid, signal.SIGTERM); self.p.wait(120)
        except Exception:
            try: os.killpg(self.p.pid, signal.SIGKILL)
            except Exception: pass
        L = [hide(l)[:700] for l in self.lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l and "/api/health" not in l and "progress\"" not in l]
        out.with_name(f"server_{self.arm}.log").write_text("\n".join(L), encoding = "utf-8")

    def load(self, x, repo, timeout = 3600, **kw):
        t = time.time()
        try: st = self.c.images_load(repo, timeout = timeout, poll = 1.0, **kw)
        except Exception as ex: x["error"] = hide(getattr(ex, "detail", ex))[:700]; x["load_s"] = round(time.time() - t, 1); return None
        x["load_s"] = round(time.time() - t, 1); x["status"] = {k: hide(st.get(k)) for k in ("family", "base_repo", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "generation_defaults")}; return st

    def draw(self, x, name, prompt, **kw):
        t = time.time(); g = self.c.images_generate(prompt, timeout = 3000, **{"width": 1024, "height": 1024, **kw}); i = (g.get("images") or [g])[0]
        b = self.c.images_file(i["id"]); f = out.with_name(name + ".png"); f.write_bytes(b); from PIL import Image
        import io
        im = Image.open(io.BytesIO(b)).convert("RGB"); d = {"s": round(time.time() - t, 1), "px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size, "steps": i.get("steps"), "guidance": i.get("guidance"), "loras": hide(i.get("loras"))[:200]}
        x.setdefault("pictures", {})[name] = d; print(self.arm, name, json.dumps(d), flush = True); save(); return f


def cell(name):
    x = r["cells"][name] = {"ok": False}; print("CELL", name, round((time.time() - T0) / 60, 1), "min", flush = True); return x


TINY = """import sys, json, importlib, types
from pathlib import Path
try: import pytest
except ImportError:
    # the runner's Python has no pytest; the file is only read for its model builders
    class Any:
        def __getattr__(self, n): return self
        def __call__(self, *a, **k): return a[0] if len(a) == 1 and callable(a[0]) and not k else (lambda f: f)
    m = types.ModuleType('pytest'); m.importorskip = importlib.import_module; m.fixture = m.mark = m.param = Any(); sys.modules['pytest'] = m
sys.path[:0] = [sys.argv[1], sys.argv[1] + '/tests']
import test_diffusion_files_with_a_container_prefix as t, diffusers
from safetensors.torch import save_file
root = Path(sys.argv[2]); (root / 'picks').mkdir(parents = True, exist_ok = True)
m = t._filled(diffusers.Flux2Transformer2DModel(patch_size = 1, in_channels = 16, num_layers = 1, num_single_layers = 1, attention_head_dim = 16, num_attention_heads = 2, joint_attention_dim = 96, timestep_guidance_channels = 32, axes_dims_rope = (4, 4, 4, 4), guidance_embeds = False))
t._klein_base(root / 'base', m); s = t._published_flux2(m)
save_file(s, str(root / 'picks/published.safetensors')); save_file(t._with_prefix(s), str(root / 'picks/prefixed.safetensors'))
print('tiny model written')"""


def tiny(base, head):
    q = subprocess.run([sys.executable, "-c", TINY, str(head), str(tmp / "tiny")], env = dict(env, PYTHONPATH = str(head)), cwd = head, capture_output = True, text = True); r["tiny"] = (q.stdout + q.stderr)[-1500:]; print(r["tiny"], flush = True); assert q.returncode == 0, "tiny model not written"
    k = dict(model_kind = "single_file", base_repo = str(tmp / "tiny/base"), family_override = "flux.2-klein")
    for arm, be in (("B", base), ("H", head)):
        s = Server(arm, be)
        try:
            x = cell(f"tiny_{arm}")
            got = {}
            for f in ("prefixed", "published"):
                y = x[f] = {}; st = s.load(y, str(tmp / "tiny/picks"), gguf_filename = f + ".safetensors", **k)
                if st: s.draw(y, f"{arm}_{f}", "a cat", width = 256, height = 256, steps = 2, seed = 0); got[f] = y["pictures"][f"{arm}_{f}"]["px"]
            x["ok"] = ("prefixed" not in got and "published" in got) if arm == "B" else (len(got) == 2 and got["prefixed"] == got["published"]); x["why"] = json.dumps({z: x[z].get("error") for z in ("prefixed", "published")})[:600]; save()
        finally: s.stop()


def full(base, head):
    from huggingface_hub import hf_hub_download
    os.environ["HF_ENDPOINT"] = hubpin.start(); fig = out.with_name("figure.png"); b64 = lambda f: base64.b64encode(f.read_bytes()).decode()

    def edit(s, name, steps = 20):
        x = cell(name); d = s.uh / "studio" / "loras" / "diffusion"; d.mkdir(parents = True, exist_ok = True)
        lf = subprocess.run([sys.executable, "-c", "import sys; from huggingface_hub import hf_hub_download as g; print(g(sys.argv[1], sys.argv[2]))", ORG + "/Qwen-Image-Edit", "split_files/loras/Qwen-Image-Edit-2509-Anything2RealAlpha.safetensors"], env = dict(env, HF_ENDPOINT = hubpin.start()), capture_output = True, text = True); assert lf.returncode == 0, lf.stderr[-500:]
        roots = [d] + [q for q in (s.uh / "studio").rglob("loras") if q.is_dir()]
        for q in {str(z): z for z in roots}.values(): shutil.copy(lf.stdout.strip().splitlines()[-1], q / "anything2real.safetensors")
        L = s.c.get("/api/models/diffusion-loras", params = {"family": "qwen-image-edit"}); L = L.get("loras") if isinstance(L, dict) else L; ids = [e["id"] for e in L or [] if "anything2real" in json.dumps(e).lower()]; x["lora_ids"] = ids; assert ids, str(L)[:300]
        if not s.load(x, "unsloth/Qwen-Image-Edit-2509-GGUF", gguf_filename = "qwen-image-edit-2509-Q4_K_M.gguf"): return
        s.draw(x, name, EDIT, init_image = b64(fig), workflow = "edit", steps = steps, guidance = 4.0, seed = 11, loras = [{"id": ids[0], "weight": 1.0}])
        x["log"] = [hide(l)[:300] for l in s.lp.read_text(errors = "replace").splitlines() if "lora" in l.lower() and "info" in l.lower()][-12:]; x["ok"] = True; save()

    def guard(f, *z):
        try: f(*z)
        except Exception as ex: n = list(r["cells"])[-1]; r["cells"][n].setdefault("error", hide(getattr(ex, "detail", ex))[:700]); print("ERROR", n, r["cells"][n]["error"], flush = True); save()

    def krea(s, name, repo, **kw):
        x = cell(name); st = s.load(x, repo, **kw)
        if st:
            for i, q in enumerate(PROMPTS): s.draw(x, f"{name}_{i}", q, steps = 8, guidance = 0.0, seed = 100 + i)
            x["ok"] = True
            if name == "krea_file": s.draw(x, "figure", FIGURE, steps = 8, guidance = 0.0, seed = 7)
        save()

    def qwen(s):
        x = cell("qwen_plain_fp8")
        if s.load(x, ORG + "/Qwen-Image", gguf_filename = "split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors"): s.draw(x, "qwen_plain_fp8", PROMPTS[1], steps = 20, guidance = 4.0, seed = 101); x["ok"] = True
        save()

    def speed(s):
        x = cell("speed_4steps"); st = s.load(x, "lightx2v/Qwen-Image-2512-Lightning", gguf_filename = "qwen_image_2512_fp8_e4m3fn_scaled_4steps_v1.0.safetensors")
        if not st: return
        d = st.get("generation_defaults") or {}; s.draw(x, "speed_defaults", PROMPTS[1], steps = d.get("steps"), guidance = d.get("guidance"), seed = 101)
        y = s.c.post("/v1/images/generations", {"prompt": PROMPTS[1], "size": "1024x1024", "n": 1, "seed": 101}, timeout = 3000); x["openai_route"] = {k: str(v)[:80] for k, v in y.items()}
        g = s.c.images_gallery(limit = 3); g = g.get("images") or g.get("items") or []; x["openai_recorded"] = {k: g[0].get(k) for k in ("steps", "guidance")} if g else None
        s.draw(x, "speed_user_6", PROMPTS[1], steps = 6, guidance = 1.0, seed = 101)
        x["ok"] = d == {"steps": 4, "guidance": 1.0} and x["pictures"]["speed_user_6"]["steps"] in (6, None); x["why"] = str(d); save()

    F = dict(gguf_filename = "krea2_turbo_fp8.safetensors")
    if a.cells in ("edit", "edit_one"):
        shutil.copy(Path(__file__).with_name("r30s") / "figure.png", fig)
        for n, be, look, name, steps in (("H", head, None, "edit_head", 20), ("B", base, None, "edit_main", 20), ("LB", base, "keep", "look_main", 8), ("LN", head, "nofix", "look_kept", 8)):
            if a.cells == "edit_one" and n != "H": continue
            s = Server(n, be, look)
            try: guard(edit, s, name, steps)
            finally: s.stop()
            h = out.with_name(f"half_{n}.json")
            if look: r["cells"][name]["half"] = json.loads(h.read_text()) if h.exists() else None; r["cells"][name]["ok"] = h.exists(); save()
        return
    s = Server("H", head)
    try:
        # the same 12.9 GB file as the most downloaded one
        guard(lambda: krea(s, "krea_file", "AlperKTS/Krea2_FP8", **F))
        guard(lambda: krea(s, "krea_own_fp8", "unsloth/Krea-2-Turbo", transformer_quant = "fp8"))
        guard(qwen, s); guard(speed, s)
        if fig.exists(): guard(edit, s, "edit_head")
    finally: s.stop()
    s = Server("B", base)
    try:
        x = cell("krea_file_main"); st = s.load(x, "AlperKTS/Krea2_FP8", **F); x["ok"] = st is None and "not a Krea 2 transformer key" in x.get("error", ""); x["why"] = x.get("error"); save()
        if fig.exists(): guard(edit, s, "edit_main")
    finally: s.stop()


try:
    import torch
    from importlib.metadata import version
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["versions"] = {}
    for n in ("diffusers", "transformers", "torchao", "peft"):
        try: r["versions"][n] = version(n)
        except Exception as e: r["versions"][n] = repr(e)[:80]
    print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "reads_saved_names" in (z / "core/inference/diffusion_single_file_converters.py").read_text(encoding = "utf-8") for k, z in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        if a.cells not in ("full", "edit", "edit_one"): tiny(base, head)
        if a.cells != "tiny":
            assert all(c.get("ok") for c in r["cells"].values()), "the tiny cells failed, so no real file is fetched"
            full(base, head)
except Exception as e: r["error"] = hide(repr(e))[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
