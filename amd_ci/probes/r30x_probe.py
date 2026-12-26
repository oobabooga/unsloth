#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: an INT8 file from a folder against the same model picked on the Hub, bit for bit."""
import argparse, base64, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r30x"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--cells", default = "tiny")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "cells": {}}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r30x"; tmp.mkdir(parents = True, exist_ok = True); pw = "r30x-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
HIDE = re.compile("com" + "fy", re.I); hide = lambda s: HIDE.sub("*", str(s))
PRE = ("text_encoder/*", "text_encoder_2/*", "tokenizer/*", "processor/*", "vae/*", "scheduler/*", "*.json", "transformer/config.json")
PROMPTS = ["A red wooden rowing boat on a calm mountain lake at sunrise, mist over the water, pine forest behind it, photo.",
           "A shop window with a hand-painted sign that says OPEN DAILY above a row of fresh bread loaves, warm evening light.",
           "An orange tabby cat asleep on a stack of old books beside a rainy window, soft light, shallow depth of field."]


class Server:
    def __init__(self, arm, be):
        from studio_client import StudioClient
        self.arm, self.lp = arm, tmp / f"server_{arm}.log"
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        self.uh = tmp / f"user_{arm}_{port}"; (self.uh / "studio").mkdir(parents = True, exist_ok = True)
        e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), HOME = str(self.uh), XDG_CACHE_HOME = str(self.uh / ".cache"), UNSLOTH_STUDIO_HOME = str(self.uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw)
        self.p = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(self.lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        self.c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if self.p.poll() is not None: raise RuntimeError(f"server exited {self.p.returncode}: " + self.lp.read_text(errors = "replace")[-1500:])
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


PICKS = [("Qwen/Qwen-Image-2.1-Turbo", "unsloth/Qwen-Image-2.1-Turbo-FP8", "Qwen-Image-2.1-Turbo-INT8-ConvRot.safetensors", None, {}),
         ("black-forest-labs/flux-3-image-klein", "unsloth/flux-3-image-klein-FP8", "flux-3-image-klein-INT8-ConvRot.safetensors", "my model.safetensors", {"family_override": "flux.3-klein"})]


def cells(base, head):
    from huggingface_hub import hf_hub_download
    s = Server("H", head); picks = tmp / "picks"
    try:
        for n, (repo, hosted, file, renamed, extra) in enumerate(PICKS):
            x = cell(repo.split("/")[1]); got = {}
            try:
                def one(arm, where, **kw):
                    y = x[arm] = {}; mark = len(s.lp.read_text(errors = "replace")); st = s.load(y, where, **kw)
                    if st is None: return None
                    y["shown"] = {k: str(st.get(k)).replace(str(tmp), "TMP") for k in ("repo_id", "display_repo_id", "model_kind", "gguf_filename")}
                    d = st.get("generation_defaults") or {}; y["defaults"] = d
                    px = []
                    for i in (0, 1): s.draw(y, f"{n}_{arm}_{i}", PROMPTS[i], steps = d.get("steps") or 8, guidance = d.get("guidance") or 0.0, seed = 101 + i); px.append(y["pictures"][f"{n}_{arm}_{i}"]["px"])
                    y["log"] = [hide(l).replace(str(tmp), "TMP")[:300] for l in s.lp.read_text(errors = "replace")[mark:].splitlines() if "prequant" in l or "hosted" in l][-12:]
                    g = s.c.images_gallery(limit = 1); g = g.get("images") or g.get("items") or [{}]; y["recorded"] = {k: str(g[0].get(k, g[0].get("model") if k == "repo_id" else None)).replace(str(tmp), "TMP") for k in ("repo_id", "gguf_filename", "model_kind", "transformer_quant")}; save()
                    return px
                got["hub"] = one("hub", repo, transformer_quant = "int8")
                f = Path(subprocess.run([sys.executable, "-c", "import sys; from huggingface_hub import hf_hub_download as g; print(g(sys.argv[1], sys.argv[2]))", hosted, file], env = dict(env, HF_ENDPOINT = hubpin.start()), capture_output = True, text = True, check = True).stdout.strip().splitlines()[-1])
                d = picks / str(n); d.mkdir(parents = True, exist_ok = True); name = renamed or file; shutil.copyfile(f, d / name)
                got["folder"] = one("folder", str(d), gguf_filename = name, model_kind = "single_file", **extra)
                if got["hub"] != got["folder"]: got["hub_again"] = one("hub_again", repo, transformer_quant = "int8")
                x["other_precision"] = {}; s.load(x["other_precision"], str(d), gguf_filename = name, model_kind = "single_file", transformer_quant = "fp8", **extra)
                x["ok"] = bool(got["hub"]) and got["hub"] == got["folder"] and "already holds INT8 weights" in x["other_precision"].get("error", "") and x["folder"]["shown"]["gguf_filename"] == name
            except Exception as ex: x["error"] = hide(getattr(ex, "detail", ex))[:700]
            x["why"] = json.dumps(got)[:300]; save()
    finally: s.stop()
    s = Server("B", base)
    try:
        for n, (repo, hosted, file, renamed, extra) in enumerate(PICKS):
            x = cell("main_" + repo.split("/")[1]); st = s.load(x, str(picks / str(n)), gguf_filename = renamed or file, model_kind = "single_file", **extra); x["ok"] = st is None; x["why"] = x.get("error"); save()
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
        cells(base, head)
except Exception as e: r["error"] = hide(repr(e))[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
