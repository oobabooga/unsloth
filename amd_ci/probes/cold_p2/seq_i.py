"""seq_i.py BACKEND klein|worker: one fresh process, the imports of a load after the server's own, or of the LTX-2.5 encoder process."""
import importlib, json, os, sys, time
B, KIND = sys.argv[1:3]; sys.path.insert(0, B); os.chdir(B); P = []
def T(n, f):
    a = len(sys.modules); t = time.perf_counter()
    try: r = f(); e = []
    except Exception as x: r, e = None, [repr(x)[:120]]
    P.append([n, round(time.perf_counter() - t, 3), len(sys.modules) - a] + e); return r
imp = importlib.import_module
if KIND == "worker":
    t1 = time.perf_counter(); T("torch", lambda: imp("torch")); T("transformers", lambda: imp("transformers"))
    if not hasattr(imp("transformers"), "Gemma4UnifiedForConditionalGeneration"): T("modeling (Qwen3-VL here, no Gemma 4 in this transformers)", lambda: imp("transformers").Qwen3VLForConditionalGeneration)
    else: T("Gemma 4 class", lambda: imp("transformers").Gemma4UnifiedForConditionalGeneration)
else:
    T("server", lambda: (imp("main"), imp("core.inference.diffusion"), imp("core.inference.video"))); t1 = time.perf_counter()
    from utils import torch_warmup as W
    T("torch._dynamo", lambda: W.gate_torch_stack_import("image load")); T("diffusers", lambda: (imp("diffusers"), imp("diffusers.hooks")))
    d = imp("diffusers"); T("classes", lambda: (d.Flux2Transformer2DModel, d.AutoencoderKLFlux2)); T("unsloth_zoo patches", lambda: imp("unsloth_zoo.temporary_patches.utils"))
print("SEQ " + json.dumps({"load": round(time.perf_counter() - t1, 3), "parts": P}), flush = True)
