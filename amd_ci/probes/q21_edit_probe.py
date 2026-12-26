#!/usr/bin/env python3
"""Probe: Qwen-Image-2.1 GGUF text to image, Edit and Reference through Studio's image backend, fp16, the low-RAM route and a 6 GB discrete card forced."""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

CHILD = r'''
import base64, dataclasses, io, json, os, sys, time, traceback
sys.path.insert(0, sys.argv[1]); dst = sys.argv[2]; pics = sys.argv[3]
os.environ["UNSLOTH_DIFFUSION_SMALL_HOST"] = "1"
import torch
from PIL import Image, ImageDraw
import core.inference.diffusion as D
import core.inference.diffusion_device as DD
out = {"file": D.__file__, "torch": torch.__version__, "hip": torch.version.hip, "steps": {}}
def save():
    with open(dst, "w", encoding="utf-8") as f: f.write(json.dumps(out, default=str))
real = D.resolve_diffusion_device_target
def fp16(*a, **k):
    t = real(*a, **k)
    return dataclasses.replace(t, dtype=torch.float16) if t.device == "cuda" else t
D.resolve_diffusion_device_target = DD.resolve_diffusion_device_target = fp16
import core.inference.diffusion_memory as DM
def rtx2060(backend, *a, **k):
    used = torch.cuda.memory_reserved() // 2**20
    return max(0, 5200 - used), 6144, "discrete_vram", None
DM._cuda_memory_reading = rtx2060
_decide = D.decide_small_host
def as_cuda(comps, dtype, **k):
    r = _decide(comps, dtype, **dict(k, device="cuda", refuse_when_ineligible=False))
    out["small_host"] = [r.engaged, r.reason, str(r.storage_dtypes)]
    return r
D.decide_small_host = as_cuda
try:
    import transformers, diffusers
    out["versions"] = [transformers.__version__, diffusers.__version__]
    im = Image.new("RGB", (512, 512), (90, 150, 210)); d = ImageDraw.Draw(im)
    d.rectangle((0, 380, 512, 512), fill=(70, 130, 60)); d.ellipse((150, 170, 362, 382), fill=(220, 60, 40))
    b = io.BytesIO(); im.save(b, "PNG"); ref = base64.b64encode(b.getvalue()).decode()
    be = D.DiffusionBackend()
    t0 = time.time()
    be.begin_load("unsloth/Qwen-Image-2.1-GGUF", gguf_filename="qwen-image-2.1-Q4_K_M.gguf", text_encoder_quant="none")
    while True:
        p = be.load_progress() or {}
        if p.get("phase") == "ready": break
        if p.get("phase") == "error": raise RuntimeError("load: " + str(p.get("error")))
        time.sleep(3)
    out["load_s"] = time.time() - t0
    st = be.status()
    out["status"] = {k: st.get(k) for k in ("dtype", "offload_policy", "text_encoder_quant", "memory_mode")}
    te = be._state.pipe.text_encoder
    out["streamed_layers"] = sum(bool(getattr(m, "_unsloth_mmap_streamed", False)) for m in te.modules())
    out["pos_embed_dtype"] = str(te.model.visual.pos_embed.weight.dtype)
    save()
    for name, prompt, extra in (("txt2img", "A red ball on grass", {}),
                                ("edit", "Make the ball bright yellow", dict(init_image=ref, workflow="edit")),
                                ("reference", "The same ball on a beach", dict(init_image=ref, workflow="reference"))):
        t0 = time.time()
        try:
            r = be.generate(prompt=prompt, width=512, height=512, steps=8, guidance=1.0, seed=7, **extra)
            img = r["images"][0]
            if isinstance(img, dict): img = img.get("image") or img.get("b64_json")
            if isinstance(img, str): img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
            img = img.convert("RGB"); img.save(os.path.join(pics, name + ".png"))
            out["steps"][name] = {"ok": True, "s": time.time() - t0, "extrema": img.convert("L").getextrema()}
        except Exception as e:
            out["steps"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300],
                                  "at": [l.strip() for l in traceback.format_exc().splitlines() if 'File "' in l][-5:]}
        print(name, out["steps"][name], flush=True); save()
except BaseException as e:
    out["fatal"] = f"{type(e).__name__}: {e}"[:500]; out["tb"] = traceback.format_exc()[-2500:]
save()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    pics = out.parent / ("pics_" + a.state)
    pics.mkdir(parents=True, exist_ok=True)
    backend = a.checkout.resolve() / "studio" / "backend"
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "o.json"
        p = subprocess.run([sys.executable, "-c", CHILD, str(backend), str(dst), str(pics)], cwd=backend,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        (pics / "log.txt").write_text(p.stdout, encoding="utf-8")
        print(p.stdout[-6000:])
        obs = json.loads(dst.read_text(encoding="utf-8")) if dst.exists() else {"fatal": f"child exit {p.returncode}", "tb": p.stdout[-2500:]}
    obs["state"] = a.state
    out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
