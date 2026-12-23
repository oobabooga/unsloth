"""FLUX.2 klein 4B at Auto, six new prompts with a pause between them: python bgk.py CHECKOUT GAP_S OUT.json"""
import hashlib, json, os, sys, time, traceback, threading
CK, GAP, OUT = sys.argv[1], float(sys.argv[2]), sys.argv[3]
sys.path.insert(0, os.path.join(CK, "studio", "backend"))
import torch
from core.inference import diffusion as D
assert os.path.realpath(D.__file__).startswith(os.path.realpath(CK))
R = {"gap": GAP, "images": []}
P = ["a red fox in fresh snow", "a harbour at sunset with small boats", "a glass teapot on a wooden table", "an old library with tall windows", "a mountain lake under a starry sky", "a street market in the rain"]
try:
    e = D.DiffusionBackend(); t = time.time(); e.begin_load("black-forest-labs/FLUX.2-klein-4B", local_files_only = False)
    while True:
        p = e.load_progress() or {}
        if p.get("phase") == "ready": break
        if p.get("phase") == "error" or time.time() - t > 2400: raise RuntimeError(f"load: {p}")
        time.sleep(0.2)
    R["load_s"] = round(time.time() - t, 1); R["resolved"] = {k: (v.get("value"), v.get("source")) for k, v in (e.status().get("resolved") or {}).items() if isinstance(v, dict)}
    torch.cuda.reset_peak_memory_stats(); time.sleep(3)
    for i, prompt in enumerate(P):
        if i: time.sleep(GAP)
        t = time.perf_counter(); r = e.generate(prompt = prompt, width = 1024, height = 1024, steps = 4, guidance = 1.0, seed = 100 + i); s = time.perf_counter() - t
        im = r["images"][0].convert("RGB"); im.save(OUT.replace(".json", f"_{i + 1}.png"))
        R["images"].append({"s": round(s, 2), "sha": hashlib.sha256(im.tobytes()).hexdigest()[:10], "reserved_peak": round(torch.cuda.max_memory_reserved() / 2**30, 2), "alloc_peak": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
    R["ok"] = True
except BaseException as x:
    traceback.print_exc(); R["error"] = repr(x)[:400]
json.dump(R, open(OUT, "w"), indent = 1, default = str)
print("BGK", os.path.basename(OUT), "load", R.get("load_s"), [q["s"] for q in R["images"]], [q["sha"] for q in R["images"]], "peak", R["images"][-1:] and R["images"][-1]["reserved_peak"], {k: R.get("resolved", {}).get(k) for k in ("speed_mode", "transformer_quant", "attention_backend")}, R.get("error"), flush = True); sys.stdout.flush(); os._exit(0 if R.get("ok") else 1)
