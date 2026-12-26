"""arm.py ENCODER OUT_DIR PLAN: one Studio load of FLUX.3 klein Q6_K; PLAN = layout:prompt,... The starting noise is one set of NumPy numbers, filled in as
picture (channel, row, column) or as tokens (token, channel)."""
import faulthandler, hashlib, json, logging, os, sys, time, traceback
from pathlib import Path
faulthandler.enable(); sys.path.insert(0, os.getcwd()); te, out, plan = sys.argv[1], Path(sys.argv[2]), [w.split(":") for w in sys.argv[3].split(",")]
os.environ["UNSLOTH_DIFFUSION_GGUF_INT8"] = "0"; logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
import numpy as np, torch
from core.inference import diffusion as d, diffusion_flux3 as f3
P = ["a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light"]
r = {"encoder": te, "pics": []}; rf = out / f"arm_{te}.json"; save = lambda: rf.write_text(json.dumps(r, indent = 1)); LAY, SEEN = ["picture"], []
draw = lambda shape: np.random.Generator(np.random.PCG64([4242, 0])).standard_normal(shape).astype("<f4")
def noise(seed, height, width):
    h, w = height // 16, width // 16; pic = draw((1, 128, h, w)); x = pic if LAY[0] == "picture" else draw((h * w, 128)).reshape(h, w, 128).transpose(2, 0, 1)[None].copy()
    SEEN.append(dict(layout = LAY[0], seed = int(seed), sha = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16], corr = round(float(np.corrcoef(x.ravel(), pic.ravel())[0, 1]), 4))); print("NOISE", json.dumps(SEEN[-1]), flush = True)
    return torch.from_numpy(x).to(torch.bfloat16)
try:
    assert callable(f3.reference_noise); f3.reference_noise = noise; b = d.DiffusionBackend(); t = time.time()
    b.begin_load(repo_id = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q6_K.gguf", text_encoder_quant = te, transformer_cache = "off")
    while (p := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(1)
    if p["phase"] != "ready": raise RuntimeError(str(p)[:900])
    s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "speed_optims", "attention_backend", "device")}; print("STATUS", json.dumps(r["status"]), flush = True)
    sch = getattr(b._state.pipe, "scheduler", None); r["shift"] = str(getattr(getattr(sch, "config", None), "shift", None))
    for lay, i in plan:
        LAY[0] = lay; n = len(SEEN); t = time.time(); im = b.generate(prompt = P[int(i)], width = 1024, height = 1024, steps = 16, seed = 4242, guidance = 1.0)["images"][0]; dt = round(time.time() - t, 2)
        if len(SEEN) != n + 1: raise RuntimeError(f"VOID: noise drawn {len(SEEN) - n} times")
        k = sum(1 for x in r["pics"] if (x["layout"], x["prompt"]) == (lay, int(i))); im.save(out / f"pic_{te}_{lay}_{i}_{k}.png")
        r["pics"].append(dict(layout = lay, prompt = int(i), s = dt, noise = SEEN[-1], px = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:16])); print("PIC", json.dumps(r["pics"][-1]), flush = True); save()
    sch = getattr(b._state.pipe, "scheduler", None); g = getattr(sch, "sigmas", None); r["sigmas"] = [round(float(v), 6) for v in g] if g is not None else None; print("SIGMAS", r["sigmas"], r["shift"], flush = True); r["done"] = True; save()
except BaseException: r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
os._exit(0)
