"""Studio's own server, unchanged decisions; only prints what the check that decides which model makes room was told and what it answered."""
import json, os, runpy, sys
sys.path.insert(0, os.getcwd())
import core.inference.gpu_residency as g
def say(*a): print("DECIDE", *a, flush = True)
real, evict, need = g.coreside_locked, g._evict_resident, g.media_load_need_mib
def coreside(owner, **k):
    try:
        n = k.get("need_mib"); rec = {o: dict(v) for o, v in g._media_records().items()}; say("owner", owner, "policy", k.get("policy"), "need", dict(n) if n else n, "weights", getattr(n, "weights_mib", None), "headroom", getattr(n, "headroom_mib", None), "gpu_ids", k.get("gpu_ids"), "evict_first", k.get("evict_first"), "loaded", {o: list(v) if v else v for o, v in g.arb._view().items()}, "priced", rec, "busy", {o: list(g._media_busy(o)) for o in rec}, "free", g._free_mib_by_gpu(), "answer", g.can_load_alongside(owner, n) if n else None)
    except Exception as ex: say("print failed", repr(ex))
    try: r = real(owner, **k); say("-> stays", sorted(g.arb._view())); return r
    except Exception as ex: say("-> refused", repr(ex)[:300]); raise
def media_need(*a, **k): r = need(*a, **k); say("media need", a[0], dict(r) if r else r, "gpu ids", g._media_gpu_ids()); return r
def evicted(name, *a, **k): say("-> evicts", name); return evict(name, *a, **k)
g.coreside_locked, g.media_load_need_mib, g._evict_resident = coreside, media_need, evicted
price = g._video_need
def traced(request, ordinal):
    """The line at which the price was given up, and the values it had then."""
    last = {}
    def local(frame, event, arg):
        if event in ("line", "return"): last.update(line = frame.f_lineno, vals = {k: repr(v)[:260] for k, v in frame.f_locals.items() if k in ("repo", "name", "kind", "native", "paths", "components", "sizes", "weights")})
        if event == "exception": last["raised"] = repr(arg[1])[:300]
        return local
    def top(frame, event, arg): return local if frame.f_code is price.__code__ else None
    sys.settrace(top)
    try: r = price(request, ordinal)
    finally: sys.settrace(None)
    from core.inference.diffusion import hub_cache_dir; from huggingface_hub import constants; from pathlib import Path
    say("price", r, json.dumps(last), "hub_cache_dir", str(hub_cache_dir()), "HF_HUB_CACHE", constants.HF_HUB_CACHE, "gguf found", [str(q)[-170:] for d in {str(hub_cache_dir()), constants.HF_HUB_CACHE} for q in Path(d).glob(f"models--{request.model_path.replace('/', '--')}/**/*.gguf")]); return r
g._video_need = traced
sys.argv[0] = "run.py"; runpy.run_path("run.py", run_name = "__main__")
