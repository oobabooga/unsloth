"""One fresh process: what the server has imported when it is ready, then the import sequence of one load. seq.py BACKEND KIND [lean|pre|record] FILELIST"""
import json, os, sys, threading, time
B, KIND, MODE, LIST = sys.argv[1:5]
sys.path.insert(0, B); os.chdir(B)
P = []; t0 = time.perf_counter()
def T(n, f):
    a = len(sys.modules); t = time.perf_counter()
    try: r = f(); e = None
    except Exception as x: r, e = None, repr(x)[:160]
    P.append((n, round(time.perf_counter() - t, 3), len(sys.modules) - a) + ((e,) if e else ())); return r
imp = lambda *m: [__import__("importlib").import_module(x) for x in m]
if KIND == "worker":
    from utils.lean_media_imports import install_lean_media_imports as _lean
    T("lean finder", _lean)
    side = os.environ.get("SIDECAR")
    if side: sys.path.insert(0, side)
    print("MARK begin", file = sys.stderr, flush = True)
    T("torch", lambda: imp("torch")); tf = T("transformers", lambda: imp("transformers"))
    T("Gemma4Unified class", lambda: tf[0].Gemma4UnifiedForConditionalGeneration)
    T("AutoTokenizer", lambda: tf[0].AutoTokenizer)
    T("tokenizer_hub_probe", lambda: imp("core.inference.tokenizer_hub_probe"))
    T("accelerate", lambda: imp("accelerate"))
    T("prequant_safetensors", lambda: imp("core.inference.prequant_safetensors"))
    T("video_ltx25", lambda: imp("core.inference.video_ltx25"))
    T("video_minimax_h3_te", lambda: imp("core.inference.video_minimax_h3_te"))
    T("te_embed_host + truncate + shared_mapping", lambda: imp("core.inference.diffusion_te_embed_host", "core.inference.diffusion_te_truncate", "core.inference.rocm_shared_mapping"))
else:
    T("server: import main", lambda: imp("main")); import torch
    T("server: image + video backends", lambda: imp("core.inference.diffusion", "core.inference.video"))
    srv = len(sys.modules); known = set(sys.modules)
    if MODE == "pre":     # read every file the load will import, 16 at once, beside the import
        from concurrent.futures import ThreadPoolExecutor
        F = json.load(open(LIST))
        def rd(f):
            try: open(f, "rb").read()
            except OSError: pass
        t = time.perf_counter(); ex = ThreadPoolExecutor(16); fut = [ex.submit(rd, f) for f in F]
        if os.environ.get("PRE_WAIT"): [x.result() for x in fut]; P.append(("read ahead alone", round(time.perf_counter() - t, 3), len(F)))
    if MODE == "serial":     # what one open + read per file costs, nothing imported
        t = time.perf_counter(); F = json.load(open(LIST)); b = sum(len(open(f, "rb").read()) for f in F if os.path.exists(f)); d = time.perf_counter() - t
        P.append(("read every file, one thread", round(d, 3), len(F), f"{b / 2**20:.0f} MiB"))
    if MODE == "lean":    # packages an image load may never call: run them only on first use
        import importlib.util, importlib.abc
        LAZY = os.environ["LAZY"].split(",")
        class Lazy(importlib.abc.MetaPathFinder):
            busy = False
            def find_spec(self, name, path = None, target = None):
                if name not in LAZY or self.busy: return None
                self.busy = True
                try: s = importlib.util.find_spec(name)
                finally: self.busy = False
                if s is None or s.loader is None: return None
                s.loader = importlib.util.LazyLoader(s.loader); return s
        sys.meta_path.insert(0, Lazy())
    print("MARK begin", file = sys.stderr, flush = True); t1 = time.perf_counter()
    from utils import torch_warmup as W
    T("torch._dynamo", lambda: W.gate_torch_stack_import("image load")); W.close_dynamo_import_window(W.logger)
    T("diffusers", lambda: imp("diffusers", "diffusers.hooks")); import diffusers
    import core.inference.diffusion as D
    if KIND == "ltx":
        T("transformer class", lambda: diffusers.LTX2VideoTransformer3DModel); T("pipeline class", lambda: diffusers.LTX2Pipeline); T("vae classes", lambda: (diffusers.AutoencoderKLLTX2Video, diffusers.AutoencoderKLLTX2Audio))
    else:
        fam = D.detect_family_for_pick({"klein": "unsloth/flux-3-image-klein", "qwen": "Qwen/Qwen-Image-2.1"}[KIND], None, None)
        T("transformer class", lambda: D._family_model_class(diffusers, fam.transformer_class)); T("pipeline class", lambda: D._family_model_class(diffusers, fam.pipeline_class))
        T("vae classes", lambda: (diffusers.AutoencoderKLFlux2, diffusers.AutoencoderKLQwenImage))
    import transformers
    if KIND != "ltx": T("text encoder class", lambda: transformers.Qwen3VLForConditionalGeneration)
    T("tokenizer classes", lambda: (transformers.AutoTokenizer, transformers.AutoProcessor))
    T("torchao.quantization", lambda: imp("torchao.quantization"))
    T("unsloth_zoo patches", lambda: imp("unsloth_zoo.temporary_patches.utils"))
    T("inductor", lambda: imp("torch._inductor.compile_fx")); T("triton", lambda: imp("triton"))
    P.append(("LOAD SUM", round(time.perf_counter() - t1, 3), len(sys.modules) - srv))
    if MODE == "record":
        out = []
        for n, m in list(sys.modules.items()):
            s = getattr(m, "__spec__", None)
            if n not in known and s is not None and s.has_location: out += [x for x in (s.cached, s.origin) if x and os.path.exists(x)][:1]
        json.dump(sorted(set(out)), open(LIST, "w"))
    P.append(("unused lean packages", [k for k in os.environ.get("LAZY", "").split(",") if k in sys.modules and type(sys.modules[k]).__name__ == "_LazyModule"], 0))
P.append(("GPU", str(__import__("torch").cuda.is_available()), 0)); print("SEQ " + json.dumps({"kind": KIND, "mode": MODE, "total": round(time.perf_counter() - t0, 2), "parts": P}), flush = True)

import psutil
print("HEAVY " + json.dumps({**{p: sum(m.partition(".")[0] == p for m in sys.modules) for p in ("scipy", "sklearn", "pandas")}, "modules": len(sys.modules), "scan_shared": sys.modules.get("utils.lean_media_imports") is not None and sys.modules["utils.lean_media_imports"]._scan_shared and hasattr(__import__("importlib.metadata").metadata.packages_distributions, "_unsloth_metadata_cache"), "rss_mib": psutil.Process().memory_info().rss >> 20}), flush = True)
