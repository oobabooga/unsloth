"""In-process Studio FLUX.3 klein render on ROCm, int8 or bf16: 4 warm renders (the deferred compile engages on the
3rd), 2 timed renders, then one render under torch.profiler; device kernel time grouped by kind. JSON to --out."""
import argparse, json, os, re, sys, time, traceback
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--quant", required=True, choices=["int8", "bf16"])
ap.add_argument("--out", required=True)
ap.add_argument("--home", required=True)
ap.add_argument("--model", default="black-forest-labs/flux-3-image-klein")
ap.add_argument("--steps", type=int, default=16)
a = ap.parse_args()
os.environ["UNSLOTH_STUDIO_HOME"] = a.home
os.makedirs(a.home, exist_ok=True)
sys.path.insert(0, a.backend)
res = {"quant": a.quant, "errors": []}


def dump():
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


def kind(name):
    n = name.lower()
    for k, pats in (("w8a8_mm", ["w8a8_mm"]), ("rotq", ["rotq_rows"]), ("int8_attn", ["attn_kernel", "prep_kernel", "kv_kernel", "int8"]),
                    ("hipblaslt_gemm", ["cijk", "gemm", "hipblaslt", "matmul"]), ("flash_attn", ["flash", "fmha", "attn"]),
                    ("triton_fused", ["triton_"]), ("copy", ["copy", "elementwise_kernel", "vectorized"]),):
        if any(p in n for p in pats):
            return k
    return "other"


try:
    import torch
    from core.inference.diffusion import DiffusionBackend
    eng = DiffusionBackend()
    kw = {"transformer_quant": a.quant if a.quant == "int8" else "off"}
    t0 = time.time()
    eng.begin_load(a.model, local_files_only=False, **kw)
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            raise RuntimeError(p.get("error"))
        if time.time() - t0 > 1800:
            raise TimeoutError(str(p))
        time.sleep(0.5)
    res["load_s"] = round(time.time() - t0, 1)
    st = eng.status() or {}
    res["resolved"] = {k: st.get(k) for k in ("transformer_quant", "attention_backend", "speed_mode", "text_encoder_quant")}
    dump()
    gen = dict(prompt="a red fox in a snowy forest, photograph", width=1024, height=1024, steps=a.steps, guidance=1.0)
    for i in range(4):
        t = time.time(); eng.generate(seed=100 + i, **gen); res.setdefault("warm_s", []).append(round(time.time() - t, 2))
        dump()
    for i in range(2):
        torch.cuda.synchronize(); t = time.time(); eng.generate(seed=200 + i, **gen); torch.cuda.synchronize()
        res.setdefault("timed_s", []).append(round(time.time() - t, 2))
    dump()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        eng.generate(seed=300, **gen)
        torch.cuda.synchronize()
    groups, top = defaultdict(float), []
    for e in prof.key_averages():
        dt = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0) or 0
        if dt <= 0 or getattr(e, "device_type", None) is None:
            continue
        if str(getattr(e, "device_type", "")).endswith("CPU"):
            continue
        groups[kind(e.key)] += dt / 1000.0
        top.append((round(dt / 1000.0, 2), e.count, e.key[:160]))
    top.sort(reverse=True)
    res["profile_ms_by_kind"] = {k: round(v, 1) for k, v in sorted(groups.items(), key=lambda x: -x[1])}
    res["profile_total_ms"] = round(sum(groups.values()), 1)
    res["profile_top"] = top[:60]
except Exception:
    res["errors"].append(traceback.format_exc()[-3000:])
dump()
