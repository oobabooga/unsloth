"""Measures inside the Studio server without changing it: seconds of the LTX-2.3 assembly and its parts, own RAM after each, the text connectors' run per prompt, SHA-256 of their outputs and of every denoiser step."""
import functools, hashlib, importlib.util, json, os, sys, time


def say(**k): print("R24B " + json.dumps(k), flush = True)


def ram():
    try:
        import psutil
        i = psutil.Process().memory_info()
        if os.name == "nt": return {"private": i.private >> 20, "wset": i.rss >> 20, "peak_wset": i.peak_wset >> 20}
        s = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/self/status") if l.startswith(("RssAnon", "RssFile", "RssShmem"))}
        return {"private": s["RssAnon"] + s["RssShmem"], "file": s["RssFile"]}
    except Exception as e: return {"error": repr(e)[:80]}


def tensors(o):
    import torch
    if isinstance(o, torch.Tensor): return [o]
    if isinstance(o, dict): o = list(o.values())
    return [t for x in o for t in tensors(x)] if isinstance(o, (tuple, list)) else []


def sha(o):
    import torch
    h = hashlib.sha256()
    for t in tensors(o): h.update(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def layers(m):
    k = [type(x).__name__ for x in m.modules()]; return {"packed": k.count("GGUFLinear"), "linear": k.count("Linear"), "mib": sum(p.numel() * p.element_size() for p in m.parameters()) >> 20, "device": sorted({str(p.device) for p in m.parameters()})}


def model_call(cls, name):
    old = cls.__call__

    @functools.wraps(old)
    def call(self, *a, **k):
        import torch
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None); first = "_r24b" not in self.__dict__; self.__dict__["_r24b"] = 1; extra = layers(self) if first else {}
        sync(); t = time.perf_counter(); o = old(self, *a, **k); sync(); s = time.perf_counter() - t; say(run = name, s = round(s, 3), sha = sha(o), at = round(time.time(), 2), **extra); return o
    cls.__call__ = call
    move = cls.to

    @functools.wraps(move)
    def to(self, *a, **k):
        import torch
        t = time.perf_counter(); o = move(self, *a, **k); torch.cuda.is_available() and torch.cuda.synchronize(); s = time.perf_counter() - t
        if s > 0.05: say(move = name, s = round(s, 3), device = sorted({str(p.device) for p in self.parameters()}))
        return o
    cls.to = to


def timed(mod, fn):
    old = getattr(mod, fn)

    @functools.wraps(old)
    def f(*a, **k):
        t = time.perf_counter(); o = old(*a, **k); say(load = fn, s = round(time.perf_counter() - t, 2), ram = ram()); return o
    setattr(mod, fn, f)


def conn(m): model_call(m.LTX2TextConnectors, "connectors")
def dit(m): model_call(m.LTX2VideoTransformer3DModel, "denoiser")
def load(m): [timed(m, f) for f in ("load_ltx23_transformer", "load_ltx23_connectors", "load_ltx23_vae", "load_ltx23_audio_vae_and_vocoder", "load_ltx23_pipeline")]


WANT = {"diffusers.pipelines.ltx2.connectors": conn, "diffusers.models.transformers.transformer_ltx2": dit, "core.inference.video_ltx2": load}


class Finder:
    busy = False

    def find_spec(self, name, path = None, target = None):
        if name not in WANT or Finder.busy: return None
        Finder.busy = True
        try: spec = importlib.util.find_spec(name)
        finally: Finder.busy = False
        if spec is None or spec.loader is None: return None
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            try: WANT[name](module); say(hook = name)
            except Exception as e: say(hook = name, error = repr(e)[:200])
        spec.loader.exec_module = exec_module; return spec


sys.meta_path.insert(0, Finder())
