"""In-process Studio Qwen-Image-2.1 renders for one config (fresh process per config), int8 attention off:
bf16ref (bf16 DiT), own (Studio int8 hosted W8A8), cw (the job's ComfyUI int8 ConvRot file as a single file),
cwdq (that file dequantised to bf16 at load). Same prompts / seeds / settings as the bench cells. PNGs + JSON."""
import argparse, json, os, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--home", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--config", required=True, choices=["bf16ref", "own", "cw", "cwdq"])
ap.add_argument("--comfy-file", default="")
ap.add_argument("--prompts", required=True)
ap.add_argument("--n", type=int, default=13)
a = ap.parse_args()
if a.config == "cwdq":
    os.environ["UNSLOTH_DIFFUSION_COMFY_INT8"] = "0"
os.environ["UNSLOTH_STUDIO_HOME"] = a.home
os.makedirs(a.home, exist_ok=True)
out = Path(a.out_dir) / a.config
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, a.backend)
res = {"config": a.config, "errors": [], "renders": []}


def dump():
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


try:
    import torch
    from core.inference.diffusion import DiffusionBackend
    rows = json.loads(Path(a.prompts).read_text(encoding="utf-8"))["rows"][: a.n]
    eng = DiffusionBackend()
    kw = {"int8_attention": "off"}
    model = "Qwen/Qwen-Image-2.1"
    if a.config == "bf16ref":
        kw["transformer_quant"] = "off"
    elif a.config == "own":
        kw["transformer_quant"] = "int8"
    else:
        f = Path(a.comfy_file)
        model = str(f.parent)
        kw.update(model_kind="single_file", gguf_filename=f.name, base_repo="Qwen/Qwen-Image-2.1",
                  family_override="qwen-image-2.1")
    res["load_kwargs"] = {"model": model, **kw}
    t0 = time.time()
    eng.begin_load(model, local_files_only=False, **kw)
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            raise RuntimeError(p.get("error"))
        if time.time() - t0 > 2400:
            raise TimeoutError(str(p))
        time.sleep(0.5)
    res["load_s"] = round(time.time() - t0, 1)
    st = eng.status() or {}
    res["status"] = {k: v for k, v in st.items() if isinstance(v, (str, int, float, bool, type(None)))}
    dump()
    for r in rows:
        t = time.time()
        g = eng.generate(prompt=r["prompt"], negative_prompt=None, width=1024, height=1024, steps=25, guidance=1.0,
                         seed=r["seed"])
        img = g["images"][0]
        img.save(out / f"{r['id']}.png")
        res["renders"].append({"id": r["id"], "seed": r["seed"], "s": round(time.time() - t, 2), "ret_seed": g.get("seed")})
        dump()
except Exception:
    res["errors"].append(traceback.format_exc()[-3000:])
dump()
