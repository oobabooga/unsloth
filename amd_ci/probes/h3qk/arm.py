#!/usr/bin/env python3
"""(H3 q/k norm + RoPE copy: also records the fused q/k op's STATS per render, the shapes it saw and its device-check
verdicts. H3-Image RDNA copy: also records the H3 load report, speed levers, strided / shared-QKV census, the RDNA rotq /
shared-QKV call counts and the load-time peak allocation.)
One arm in a fresh process: load a family through Studio at its defaults, render the fixed prompt list timed,
then (optionally) a teacher-forced pass. AMD CI copy of scripts/i8def/arm.py: no nvidia-smi sampler, Windows-safe
(no ``resource``, utf-8 text I/O), the INT8 attention log lines and the Triton / compile facts kept in the record,
and the per-call probe (i8probe.py) behind I8AUTO_PROBE.

  python arm.py --root STUDIO_BACKEND --kind image|video --model REPO --tag T --out DIR [--load JSON] [--gen JSON]
                [--prompts 8] [--warmup 1] [--tf none|save|compare] [--tf-ref DIR] [--tf-prompts N]

The arm's attention is set by the caller's environment (UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL=0 native, unset auto,
1 forced). Teacher forcing: the save arm stores, at three denoise steps of each prompt (15 / 50 / 85 % of the
distinct timesteps), every tensor input and output of each DiT call; a compare arm replaces that call's tensor inputs
with the saved ones and reports relative L2 and cosine of its output against the saved output.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

PROMPTS_IMAGE = [
    "a red fox sitting in fresh snow at dawn, soft golden light, highly detailed fur",
    "a futuristic city skyline at night with neon signs reflected in wet streets",
    "a bowl of ramen with a soft boiled egg, steam rising, studio food photography",
    "an old lighthouse on a rocky cliff during a storm, waves crashing",
    "a watercolor painting of a hummingbird drinking from a purple flower",
    "a cozy wooden cabin interior with a fireplace, bookshelves and a sleeping cat",
    "portrait of an elderly fisherman with a weathered face, dramatic side lighting",
    "a vintage red bicycle leaning against a pastel yellow wall in a sunny street",
    "macro photo of a dew covered spider web in the early morning",
    "an astronaut riding a horse on the surface of mars, cinematic wide shot",
]
PROMPTS_VIDEO = [
    "a golden retriever running through a sunny meadow, slow motion, shallow depth of field",
    "waves rolling onto a black sand beach at sunset, aerial drone shot",
    "a chef tossing vegetables in a flaming wok in a busy restaurant kitchen",
    "time lapse of clouds moving over snowy mountain peaks",
    "a paper boat floating down a rain filled street gutter, close up",
    "a hummingbird hovering next to a red flower, macro, slow motion",
    "a steam train crossing a stone bridge in autumn forest, wide shot",
    "a young woman laughing while walking through a busy night market, handheld camera",
    "a koi fish swimming in a clear pond with lily pads, top down view",
    "candles flickering on a birthday cake in a dark room",
]
SEED0 = 20261113


class Sampler(threading.Thread):
    """The process tree's RSS, polled; ``take`` returns and resets the peak (no nvidia-smi on the AMD runners)."""

    def __init__(self, pid: int):
        super().__init__(daemon = True)
        self.pid = pid
        self.rss = 0.0
        self.stop_ev = threading.Event()
        self.start()

    def run(self):
        try:
            import psutil

            proc = psutil.Process(self.pid)
        except Exception:  # noqa: BLE001
            proc = None
        while not self.stop_ev.is_set():
            if proc is not None:
                try:
                    rss = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive = True))
                    self.rss = max(self.rss, rss / 2**30)
                except Exception:  # noqa: BLE001
                    pass
            self.stop_ev.wait(0.5)

    def take(self) -> dict:
        out = {"rss_gib": round(self.rss, 3)}
        self.rss = 0.0
        return out


class LogTap:
    """Keeps every log line that mentions INT8 attention or compile (Studio's loggers and stdlib)."""

    def __init__(self):
        import logging

        self.lines: list = []
        tap = self

        class H(logging.Handler):
            def emit(self, record):
                try:
                    msg = record.getMessage()
                except Exception:  # noqa: BLE001
                    return
                if any(x in msg for x in ("int8_attention", "compile", "triton", "Triton", "minimax_h3_image",
                                          "rdna", "RDNA", "h3_attn", "speed levers")):
                    tap.lines.append(f"{record.name}: {msg}"[:600])

        root = logging.getLogger()
        root.addHandler(H())


def triton_facts() -> dict:
    out = {}
    try:
        import importlib.metadata as md

        for dist in ("triton", "triton-windows", "pytorch-triton-rocm"):
            try:
                out[dist] = md.version(dist)
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)[:200]
    try:
        import triton

        out["import"] = triton.__version__
        out["file"] = str(getattr(triton, "__file__", ""))[-120:]
    except Exception as exc:  # noqa: BLE001
        out["import_error"] = repr(exc)[:200]
    return out


def leaves(obj, path = ()):
    import torch

    if torch.is_tensor(obj):
        yield path, obj
    elif isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            yield from leaves(x, path + (i,))
    elif isinstance(obj, dict):
        for k, x in obj.items():
            yield from leaves(x, path + (k,))
    elif hasattr(obj, "to_tuple") and callable(obj.to_tuple):
        yield from leaves(obj.to_tuple(), path + ("t",))


def replace(obj, saved: dict, path = ()):
    import torch

    if torch.is_tensor(obj):
        s = saved.get(path)
        if s is not None and tuple(s.shape) == tuple(obj.shape):
            return s.to(device = obj.device, dtype = obj.dtype)
        return obj
    if isinstance(obj, tuple):
        return tuple(replace(x, saved, path + (i,)) for i, x in enumerate(obj))
    if isinstance(obj, list):
        return [replace(x, saved, path + (i,)) for i, x in enumerate(obj)]
    if isinstance(obj, dict):
        return {k: replace(x, saved, path + (k,)) for k, x in obj.items()}
    return obj


def timestep_of(args, kwargs):
    import torch

    for name in ("timestep", "t", "timesteps", "sigma"):
        v = kwargs.get(name)
        if torch.is_tensor(v):
            return round(float(v.flatten()[0].float()), 4)
    if len(args) > 1 and torch.is_tensor(args[1]):
        return round(float(args[1].flatten()[0].float()), 4)
    return None


class TeacherForcing:
    """Forward hooks on every DiT: probe the calls at the chosen distinct timesteps of each prompt."""

    def __init__(self, dits, mode: str, ref: Path, steps: int, pipe):
        self.dits, self.mode, self.ref, self.pipe = dits, mode, ref, pipe
        n = max(1, int(steps))
        self.picks = sorted({min(n - 1, round(f * (n - 1))) for f in (0.15, 0.5, 0.85)})
        self.handles = []
        self.rows = []
        self.prompt = 0
        self.reset()
        for d, dit in enumerate(dits):
            self.handles.append(dit.register_forward_pre_hook(self._pre(d), with_kwargs = True))
            self.handles.append(dit.register_forward_hook(self._post(d), with_kwargs = True))

    def reset(self):
        self.seen: list = []
        self.count: dict = {}
        self.current = None
        self.probed = 0

    def _key(self, d, t):
        if t not in self.seen:
            self.seen.append(t)
        idx = self.seen.index(t)
        occ = self.count.get((d, t), 0)
        self.count[(d, t)] = occ + 1
        return idx, occ

    def _pre(self, d):
        def hook(module, args, kwargs):
            t = timestep_of(args, kwargs)
            if t is None:
                return None
            idx, occ = self._key(d, t)
            self.current = None
            if idx not in self.picks:
                return None
            name = f"p{self.prompt}_d{d}_s{idx}_o{occ}"
            self.current = (name, idx, occ, d)
            if self.mode == "save":
                saved = {p: x.detach().to("cpu", copy = True) for p, x in leaves((args, kwargs))}
                import torch
                torch.save(saved, self.ref / f"{name}_in.pt")
                return None
            path = self.ref / f"{name}_in.pt"
            if not path.exists():
                self.current = None
                return None
            import torch
            saved = torch.load(path)
            new_args, new_kwargs = replace((args, kwargs), saved)
            return tuple(new_args), new_kwargs
        return hook

    def _post(self, d):
        def hook(module, args, kwargs, output):
            if self.current is None:
                return None
            import torch
            name, idx, occ, dd = self.current
            self.current = None
            outs = [x.detach().float() for _, x in leaves(output)]
            if self.mode == "save":
                torch.save([x.to("cpu", torch.float32) for x in outs], self.ref / f"{name}_out.pt")
            else:
                path = self.ref / f"{name}_out.pt"
                if path.exists():
                    ref = torch.load(path)
                    row = {"name": name, "prompt": self.prompt, "dit": dd, "step": idx, "occ": occ, "leaves": []}
                    for i, (a, r) in enumerate(zip(outs, ref)):
                        r = r.to(a.device)
                        if a.shape != r.shape:
                            row["leaves"].append({"leaf": i, "shape_mismatch": [list(a.shape), list(r.shape)]})
                            continue
                        diff = (a - r).flatten()
                        rel = float(diff.norm() / r.flatten().norm().clamp_min(1e-30))
                        cos = float(torch.nn.functional.cosine_similarity(a.flatten(), r.flatten(), dim = 0))
                        row["leaves"].append({"leaf": i, "numel": a.numel(), "rel_l2": rel, "cos": cos})
                    self.rows.append(row)
            self.probed += 1
            if idx >= max(self.picks) and self.pipe is not None:
                # nothing later is probed: skip the rest of the denoise loop where the pipeline honours it
                try:
                    self.pipe._interrupt = True
                except Exception:  # noqa: BLE001
                    pass
            return None
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def proc_dump(dits) -> dict:
    """Per attention module of the denoiser: processor class, backend and plain attributes; plus the global flags an
    attention path can leave set."""
    import torch
    out = {}
    for d in dits:
        for name, m in d.named_modules():
            proc = getattr(m, "processor", None)
            if proc is None or not hasattr(proc, "_attention_backend"):
                continue
            attrs = {}
            for k, v in sorted(vars(proc).items()):
                attrs[k] = f"{type(v).__module__}.{type(v).__qualname__}" if k == "_unsloth_stock" else repr(v)[:120]
            out[f"{type(d).__name__}.{name}"] = {
                "cls": f"{type(proc).__module__}.{type(proc).__qualname__}", "attrs": attrs,
                "norm_q": type(getattr(m, "norm_q", None)).__name__,
                "to_out0": type(getattr(m, "to_out", [None])[0]).__name__ if hasattr(m, "to_out") else None}
    return out


def torch_flags() -> dict:
    import torch
    f = {}
    for k in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled"):
        try:
            f[k] = getattr(torch.backends.cuda, k)()
        except Exception as exc:  # noqa: BLE001
            f[k] = repr(exc)[:60]
    for k in ("allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"):
        f["matmul." + k] = getattr(torch.backends.cuda.matmul, k, None)
    f["cudnn.allow_tf32"] = torch.backends.cudnn.allow_tf32
    f["cudnn.benchmark"] = torch.backends.cudnn.benchmark
    f["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    try:
        f["sdp_priority"] = [str(x) for x in torch._C._get_sdp_priority_order()]
    except Exception as exc:  # noqa: BLE001
        f["sdp_priority"] = repr(exc)[:60]
    try:
        from torch._dynamo.utils import counters
        f["dynamo"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles", "frames")}
    except Exception as exc:  # noqa: BLE001
        f["dynamo"] = repr(exc)[:60]
    return f


def profile_render(torch, dit, step: int, run) -> dict:
    """One render with denoiser call ``step`` under torch.profiler: device time per kernel name (self), call count."""
    from torch.profiler import ProfilerActivity, profile

    box: dict = {"n": 0, "prof": None}

    def pre(mod, args):
        if box["n"] == step:
            torch.cuda.synchronize()
            box["prof"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA])
            box["prof"].__enter__()
            box["t"] = time.perf_counter()

    def post(mod, args, out):
        if box["n"] == step and box["prof"] is not None:
            torch.cuda.synchronize()
            box["wall_ms"] = round((time.perf_counter() - box["t"]) * 1e3, 2)
            box["prof"].__exit__(None, None, None)
        box["n"] += 1

    h1, h2 = dit.register_forward_pre_hook(pre), dit.register_forward_hook(post)
    try:
        run()
    finally:
        h1.remove()
        h2.remove()
    res: dict = {"step": step, "calls": box["n"], "wall_ms": box.get("wall_ms")}
    if box["prof"] is None:
        res["error"] = "profiled call not reached"
        return res
    rows = []
    for e in box["prof"].key_averages():
        us = getattr(e, "self_device_time_total", None)
        if us is None:
            us = getattr(e, "self_cuda_time_total", 0)
        if us and us > 0:
            rows.append({"name": str(e.key)[:200], "count": int(e.count), "ms": round(us / 1e3, 4)})
    rows.sort(key = lambda r: -r["ms"])
    res["device_ms"] = round(sum(r["ms"] for r in rows), 3)
    res["kernels"] = rows[:80]
    return res


def layer_compare(torch, dit, run, call: int) -> dict:
    """At DiT call ``call`` of one render: every block / conditioning Linear's output against the float32 product of
    its own (rotated) input and its dequantised weight, relative L2 per layer, grouped by kind. Same codes in every
    arm, so this isolates the activation path (rotation + act quant + GEMM epilogue) from the build."""
    from core.inference.diffusion_convrot import build_convrot_hadamard, is_rotated_linear, rotate_convrot_activation

    def dense_w(m):
        w = getattr(m, "weight", None)
        if hasattr(m, "weight_q") and hasattr(m, "weight_scale"):
            return m.weight_q.float() * m.weight_scale.view(torch.float32).float()[:, None], int(getattr(m, "rot_group", 0) or 0)
        if w is None:
            return None, 0
        if type(w).__name__ == "Int8Tensor":
            q, sc = w.qdata.float(), w.scale.float().reshape(-1, 1)
            return q * sc, int(getattr(m, "convrot_groupsize", 0) or 0) if is_rotated_linear(m) else 0
        if type(w).__name__ == "LinearActivationQuantizedTensor":
            return w.original_weight_tensor.dequantize().float(), int(getattr(m, "convrot_groupsize", 0) or 0) if is_rotated_linear(m) else 0
        return w.float(), int(getattr(m, "convrot_groupsize", 0) or 0) if is_rotated_linear(m) else 0

    mods = []
    for name, m in dit.named_modules():
        if not name.startswith(("transformer_blocks.", "context_embedder", "token_refiner.")):
            continue
        if type(m).__name__ in ("H3ImageRowPad",) or "adaln_proj" in name:
            continue
        if hasattr(m, "weight_q") or (isinstance(m, torch.nn.Linear) and getattr(m, "weight", None) is not None):
            mods.append((name.replace(".inner", ""), m))
    box = {"n": 0, "rows": {}}

    def hook(name):
        def h(mod, args, out):
            if box["n"] != call or not torch.is_tensor(out):
                return
            x = args[0]
            with torch.no_grad():
                w, g = dense_w(mod)
                if w is None:
                    return
                xf = x.float().reshape(-1, x.shape[-1])
                if g:
                    xf = rotate_convrot_activation(xf, build_convrot_hadamard(g, device = xf.device, dtype = torch.float32), g)
                ref = xf @ w.t()
                b = getattr(mod, "bias", None)
                if b is not None:
                    ref = ref + b.float()
                o = out.float().reshape(ref.shape)
                rel = float((o - ref).norm() / ref.norm().clamp_min(1e-30))
                xa = x.float().reshape(-1, x.shape[-1]).abs()
                outl = float((xa.amax(1) / xa.mean(1).clamp_min(1e-30)).median())
            box["rows"].setdefault(name, []).append({"rel": rel, "rows": int(xf.shape[0]), "rot": g,
                                                     "type": type(mod).__name__, "x_peak_over_mean": outl})
        return h

    def count(mod, args, out):
        box["n"] += 1

    handles = [m.register_forward_hook(hook(n)) for n, m in mods]
    handles.append(dit.register_forward_hook(count))
    try:
        run()
    except Exception as exc:  # noqa: BLE001
        box["error"] = repr(exc)[:300]
    finally:
        for h in handles:
            h.remove()
    by_kind: dict = {}
    for name, rows in box["rows"].items():
        if name.startswith("transformer_blocks."):
            kind = "blk." + ".".join(name.split(".")[2:])
        else:
            kind = "cond." + name.split(".")[-1] if "." in name else name
        for r in rows:
            by_kind.setdefault(kind, []).append(r["rel"])
    summ = {k: {"n": len(v), "mean": round(sum(v) / len(v), 6), "max": round(max(v), 6)} for k, v in by_kind.items()}
    per_block = {}
    for name, rows in box["rows"].items():
        if name.startswith("transformer_blocks."):
            per_block.setdefault(int(name.split(".")[1]), []).extend(r["rel"] for r in rows)
    return {"call": call, "calls_seen": box["n"], "layers": len(box["rows"]), "by_kind": summ,
            "per_block_mean": {k: round(sum(v) / len(v), 6) for k, v in sorted(per_block.items())},
            "types": sorted({r["type"] for rows in box["rows"].values() for r in rows}),
            "error": box.get("error")}


def _diag_wrap():
    """Print the hosted int8 ConvRot route's decisions (each wrapped function's result) to the arm log."""
    import functools
    import importlib

    def wrap(owner, name, label):
        fn = getattr(owner, name, None)
        if fn is None or getattr(fn, "_diag", False):
            print("DIAG missing", label, flush = True)
            return

        @functools.wraps(fn)
        def w(*x, **k):
            try:
                r = fn(*x, **k)
            except BaseException as exc:
                print("DIAG", label, "raised", repr(exc)[:300], flush = True)
                raise
            print("DIAG", label, "->", repr(r)[:300], flush = True)
            return r

        w._diag = True
        setattr(owner, name, w)

    D = importlib.import_module("core.inference.diffusion")
    for name in ("_rocm_hosted_int8_route_reason", "denoiser_prequant_source", "plan_keeps_transformer_resident",
                 "denoiser_prequant_cached"):
        wrap(D, name, f"diffusion.{name}")
    for name in ("_rocm_hosted_int8_seed", "_pipeline_planned_denoiser_scheme", "_seeded_pipeline_plan"):
        wrap(D.DiffusionBackend, name, f"backend.{name}")
    for mod, names in (("core.inference.diffusion_rocm_hosted_int8", ("rocm_image_hosted_int8_reason",
                                                                       "rocm_convrot_source",
                                                                       "load_rocm_hosted_transformer")),
                       ("core.inference.diffusion_prequant", ("hosted_prequant_refusal",)),
                       ("core.inference.diffusion_transformer_quant", ("rdna_explicit_int8_reason",
                                                                        "rdna_eager_w8a8_reason"))):
        m = importlib.import_module(mod)
        for name in names:
            wrap(m, name, f"{mod.rsplit('.', 1)[1]}.{name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--kind", default = "image")
    ap.add_argument("--model", required = True)
    ap.add_argument("--tag", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--load", default = "{}")
    ap.add_argument("--gen", default = "{}")
    ap.add_argument("--prompts", type = int, default = 8)
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--tf", default = "none")
    ap.add_argument("--tf-ref", default = "")
    ap.add_argument("--tf-prompts", type = int, default = 8)
    ap.add_argument("--save-frames-every", type = int, default = 8)
    ap.add_argument("--prof-step", type = int, default = -1,
                    help = "after the timed renders, one more render with this denoiser call under torch.profiler")
    ap.add_argument("--same-seed", type = int, default = 0,
                    help = "1: every render (warm-up and timed) uses the first prompt and the first seed")
    a = ap.parse_args()
    out = Path(a.out) / a.tag
    out.mkdir(parents = True, exist_ok = True)
    rec = {"tag": a.tag, "model": a.model, "kind": a.kind, "verdict": "running", "renders": [], "warm": [],
           "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_") or k.startswith("PYTORCH_")}}
    recp = out / "record.json"

    def save():
        recp.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")

    sampler = Sampler(os.getpid())
    sys.path.insert(0, str(Path(a.root).resolve()))
    try:
        import logging

        import torch

        logging.basicConfig(level = logging.INFO, stream = sys.stdout, format = "LOG %(name)s %(message)s")
        tap = LogTap()
        rec["triton"] = triton_facts()
        from core.inference import diffusion_int8_attention as I8
        rec["triton_available"] = bool(I8.triton_available())
        probe_on = os.environ.get("I8AUTO_PROBE", "") not in ("", "0")
        if probe_on:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import i8probe
            i8probe.install(I8, str(out / "probe.jsonl"))
        try:
            from core.inference import diffusion_int8_attention_dispatch as D
        except Exception as exc:  # noqa: BLE001 - a base tree
            D = None
            rec["dispatch_module"] = repr(exc)
        shapes: dict = {}
        impl0 = I8.int8_attention_impl

        def counted(q, k, v, *rest, **kw):
            key = f"{tuple(q.shape)}x{tuple(k.shape)} {str(q.dtype)[6:]} {q.device}"
            shapes[key] = shapes.get(key, 0) + 1
            return impl0(q, k, v, *rest, **kw)

        I8.int8_attention_impl = counted
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["cap"] = list(torch.cuda.get_device_capability(0))
        rec["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        rec["torch"] = torch.__version__
        rec["hip"] = getattr(torch.version, "hip", None)
        import diffusers
        rec["diffusers"] = diffusers.__version__
        load_kw = json.loads(a.load)
        gen_kw = json.loads(a.gen)
        t0 = time.perf_counter()
        if a.kind == "video":
            from core.inference import video as V

            frames_box: dict = {}
            orig = V.VideoBackend._encode_mp4

            def grab(video_frames, fps, audio, pipe, **k):
                frames_box["frames"], frames_box["audio"] = video_frames, audio
                return orig(video_frames, fps, audio, pipe, **k)

            V.VideoBackend._encode_mp4 = staticmethod(grab)
            engine = V.VideoBackend()
        else:
            from core.inference.diffusion import DiffusionBackend

            engine = DiffusionBackend()
        if os.environ.get("RDNA_DIAG") == "1":
            _diag_wrap()
        engine.begin_load(a.model, local_files_only = False, **load_kw)
        deadline = time.time() + 5400
        while True:
            p = engine.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.time() > deadline:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        torch.cuda.synchronize()
        rec["load_s"] = round(time.perf_counter() - t0, 2)
        rec["load_mem"] = sampler.take()
        st = engine.status() or {}
        rec["status"] = {k: st.get(k) for k in (
            "repo_id", "family", "attention_backend", "transformer_quant", "text_encoder_quant", "speed_mode",
            "memory_mode", "offload_policy", "speed_optims", "resolved", "generation_defaults", "defaults",
            "kind", "dtype", "precision", "cuda_graphs", "transformer_cache", "attention_reason",
            "compiled", "compile")}
        rec["status_multigpu"] = {k: v for k, v in st.items() if any(x in k.lower() for x in ("gpu", "split", "cfg", "placement", "device"))}
        pipe = engine._state.pipe
        from core.inference.diffusion_autoopt.targets import denoiser_dits
        dits = denoiser_dits(pipe)
        rec["dits"] = [type(d).__name__ for d in dits]
        from core.inference import diffusion_native_w8a8_rdna as RDNA
        from core.inference import diffusion_rdna_int8_tile_race as RACE
        lay = {"int8_linears": 0, "act_int8": 0, "rdna": 0, "rdna_rocm": 0, "rot_group": 0}
        for d in dits:
            for m in d.modules():
                if hasattr(m, "weight_q") and hasattr(m, "act_int8"):
                    lay["int8_linears"] += 1
                    lay["act_int8"] += int(bool(getattr(m, "act_int8", False)))
                    lay["rdna"] += int(bool(getattr(m, "_rdna", False)))
                    lay["rdna_rocm"] += int(bool(getattr(m, "_rdna_rocm", False)))
                    lay["rot_group"] += int(bool(getattr(m, "rot_group", 0)))
        rec["w8a8_layers"] = lay
        rec["rdna_state"] = RDNA.state()
        eager_mm = {"n": 0}
        _mm0 = RDNA.w8a8_mm

        def _mm_counted(*x, **k):
            # eager calls only: a traced increment would guard every compiled graph on the counter's value
            if not torch.compiler.is_compiling():
                eager_mm["n"] += 1
            return _mm0(*x, **k)

        RDNA.w8a8_mm = _mm_counted
        rotq_n = {"n": 0}
        _rotq0 = RDNA.rotq

        def _rotq_counted(*x, **k):
            if not torch.compiler.is_compiling():
                rotq_n["n"] += 1
            return _rotq0(*x, **k)

        RDNA.rotq = _rotq_counted
        from core.inference import diffusion_int8_gemm as G
        shared_n = {"n": 0}
        _shared0 = getattr(G, "_rdna_shared", None)
        if _shared0 is not None:
            def _shared_counted(x, linears):
                r = _shared0(x, linears)
                if r is not None:
                    shared_n["n"] += 1
                return r
            G._rdna_shared = _shared_counted
        try:
            from core.inference import video_minimax_h3_attn as HA
            dit0 = getattr(pipe, "transformer", None)
            rec["h3_census"] = {"strided": HA.strided_attention_count(dit0), "shared_qkv": HA.shared_qkv_count(dit0),
                                "procs": sorted({f"{type(m.processor).__name__}:{getattr(m.processor, '_unsloth_stock_dispatch', None)}:"
                                                 f"{getattr(m.processor, '_unsloth_shared_qkv', None)}:{getattr(m.processor, '_unsloth_qk_rope', None)}:"
                                                 f"{getattr(getattr(m.processor, '_attention_backend', None), 'value', getattr(m.processor, '_attention_backend', None))}"
                                                 for m in HA._h3_attention_modules(dit0)})}
        except Exception as exc:  # noqa: BLE001
            rec["h3_census"] = {"error": repr(exc)[:300]}
        rep = getattr(pipe, "_unsloth_h3_report", None)
        try:
            rec["h3_report"] = rep.as_dict() if rep is not None else None
        except Exception as exc:  # noqa: BLE001
            rec["h3_report"] = {"error": repr(exc)[:300]}
        rec["h3_levers"] = list(getattr(pipe, "_unsloth_h3_speed_levers", None) or [])
        from core.inference import video_minimax_h3_qknorm as QK
        qk_shapes: dict = {}
        _qk_impl0 = QK.qk_norm_rope_impl

        def _qk_counted(x, weight, cos, sin, eps, *r, **k):
            if not torch.compiler.is_compiling():
                key = f"{tuple(x.shape)} cos{tuple(cos.shape)} {str(x.dtype)[6:]} {r or k}"
                qk_shapes[key] = qk_shapes.get(key, 0) + 1
            return _qk_impl0(x, weight, cos, sin, eps, *r, **k)

        QK.qk_norm_rope_impl = _qk_counted
        rec["qk_module"] = QK.__file__
        rec["load_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        try:
            free, total = torch.cuda.mem_get_info()
            rec["load_mem_info_gib"] = {"free": round(free / 2**30, 2), "total": round(total / 2**30, 2)}
        except Exception:  # noqa: BLE001
            pass

        def _launches():
            return int(RACE._STATE.get("today_calls", 0)) + int(RACE._STATE.get("tile_calls", 0))
        if probe_on:
            i8probe.name_hooks(dits)
        rec["dispatch_status_load"] = D.status(pipe) if D is not None else None
        rec["int8_status_load"] = I8.status(dits[0] if dits else None)
        rec["proc_load"] = proc_dump(dits)
        rec["flags_load"] = torch_flags()
        if os.environ.get("I8DIAG_DROP") == "1":
            # the race lost from load: every raced route gives back / raises past any call, before the first forward
            routes = list(getattr(I8, "_ROUTES", []))
            for _, _, raise_floor in routes:
                raise_floor(10**9)
            rec["diag_dropped"] = len(routes)
            rec["proc_dropped"] = proc_dump(dits)
        print("LOADED", json.dumps({k: rec.get(k) for k in ("load_s", "status", "dits", "dispatch_status_load")},
                                   default = str), flush = True)
        save()
        # generation parameters: Studio's own defaults for this load
        if a.kind == "video":
            dfl = st.get("defaults") or {}
            presets = dfl.get("resolution_presets") or []
            w = gen_kw.pop("width", None) or dfl.get("default_width") or (presets[0][0] if presets else 1280)
            h = gen_kw.pop("height", None) or dfl.get("default_height") or (presets[0][1] if presets else 704)
            params = dict(width = int(w), height = int(h), num_frames = gen_kw.pop("num_frames", dfl.get("num_frames")),
                          fps = gen_kw.pop("fps", dfl.get("fps")), steps = gen_kw.pop("steps", dfl.get("steps")),
                          guidance = gen_kw.pop("guidance", dfl.get("guidance")))
            prompts = PROMPTS_VIDEO
        else:
            dfl = st.get("generation_defaults") or {}
            params = dict(width = gen_kw.pop("width", 1024), height = gen_kw.pop("height", 1024),
                          steps = gen_kw.pop("steps", dfl.get("steps", 9)),
                          guidance = gen_kw.pop("guidance", dfl.get("guidance", 0.0)))
            prompts = PROMPTS_IMAGE
        params.update(gen_kw)
        rec["params"] = params
        print("PARAMS", params, flush = True)
        # stage split: synchronised wall time at the end of the prompt encode and the start of the VAE decode
        marks: dict = {}

        def wrap(obj, name, key, at_end):
            fn = getattr(obj, name, None)
            if fn is None or getattr(fn, "_arm_wrapped", False):
                return
            import functools

            @functools.wraps(fn)
            def w(*x, **k):
                if not at_end:
                    torch.cuda.synchronize()
                    marks.setdefault(key, time.perf_counter())
                r = fn(*x, **k)
                if at_end:
                    torch.cuda.synchronize()
                    marks[key] = time.perf_counter()
                return r

            w._arm_wrapped = True
            try:
                setattr(obj, name, w)
            except Exception:  # noqa: BLE001
                pass

        wrap(pipe, "encode_prompt", "te_end", True)
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            wrap(vae, "decode", "vae_start", False)

        # denoise window: synchronised start of the first DiT call to the end of the last one, per render
        dit_box = {"t0": None, "t1": None, "n": 0}

        def _dit_pre(mod, args, kwargs = None):
            if dit_box["t0"] is None:
                torch.cuda.synchronize()
                dit_box["t0"] = time.perf_counter()

        def _dit_post(mod, args, output):
            torch.cuda.synchronize()
            dit_box["t1"] = time.perf_counter()
            dit_box["n"] += 1

        for _d in dits[:1]:
            _d.register_forward_pre_hook(_dit_pre)
            _d.register_forward_hook(_dit_post)

        def render(i: int, prompt: str, seed: int, kind: str):
            dit_box.update(t0 = None, t1 = None, n = 0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            sampler.take()
            marks.clear()
            n0 = I8.STATS.get("int8", 0)
            t0n = I8.STATS.get("triton", 0)
            nn0 = I8.STATS.get("native", 0)
            r0 = dict(D.ROUTE_STATS) if D is not None else {}
            l0, e0, tc0 = _launches(), eager_mm["n"], int(RACE._STATE.get("tile_calls", 0))
            q0, sh0 = rotq_n["n"], shared_n["n"]
            qk0 = dict(QK.STATS)
            t = time.perf_counter()
            if a.kind == "video":
                frames_box.clear()
                res = engine.generate(prompt = prompt, seed = seed, **params)
            else:
                res = engine.generate(prompt = prompt, seed = seed, **params)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            row = {"i": i, "kind": kind, "seed": seed, "wall_s": round(wall, 3),
                   "alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                   "int8_calls": I8.STATS.get("int8", 0) - n0, "triton_calls": I8.STATS.get("triton", 0) - t0n,
                   "native_calls": I8.STATS.get("native", 0) - nn0, **sampler.take(),
                   "rdna_mm_launches": _launches() - l0, "rdna_eager_mm_calls": eager_mm["n"] - e0,
                   "rdna_raced_tile_launches": int(RACE._STATE.get("tile_calls", 0)) - tc0,
                   "rdna_rotq_calls": rotq_n["n"] - q0, "rdna_shared_qkv_calls": shared_n["n"] - sh0,
                   "qk_stats": {kk: vv - qk0.get(kk, 0) for kk, vv in QK.STATS.items() if vv - qk0.get(kk, 0)}}
            if D is not None:
                row["route_calls"] = {k: v - r0.get(k, 0) for k, v in D.ROUTE_STATS.items() if v - r0.get(k, 0)}
            if dit_box["t0"] is not None and dit_box["t1"] is not None:
                row["dit_window_s"] = round(dit_box["t1"] - dit_box["t0"], 3)
                row["dit_calls"] = dit_box["n"]
            te_end, vae_start = marks.get("te_end"), marks.get("vae_start")
            if vae_start is not None:
                row["denoise_s"] = round(vae_start - (te_end if te_end is not None and te_end < vae_start else t), 3)
                row["vae_plus_post_s"] = round(t + wall - vae_start, 3)
            if te_end is not None:
                row["te_s"] = round(te_end - t, 3)
            return row, res

        def keep_media(row, res, i):
            import numpy as np
            if a.kind == "video":
                fr = frames_box.get("frames")
                if fr is not None:
                    arr = np.stack([np.asarray(f) for f in fr]) if not hasattr(fr, "shape") else np.asarray(fr)
                    if arr.dtype != np.uint8:
                        arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
                    sub = arr[:: max(1, a.save_frames_every)]
                    np.savez_compressed(out / f"r{i}.npz", frames = sub)
                    row["frames"] = int(arr.shape[0])
                au = frames_box.get("audio")
                if au is not None:
                    try:
                        wav = au[0] if isinstance(au, (tuple, list)) else au
                        wav = wav.detach().float().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype = np.float32)
                        np.save(out / f"r{i}_audio.npy", wav.astype(np.float32))
                        row["audio_shape"] = list(wav.shape)
                    except Exception as exc:  # noqa: BLE001
                        row["audio_error"] = repr(exc)[:200]
            else:
                img = res["images"][0]
                if isinstance(img, str):
                    import base64
                    import io

                    from PIL import Image
                    img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
                img.save(out / f"r{i}.png")
                import hashlib
                row["sha"] = hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()[:24]

        for j in range(a.warmup):
            if a.same_seed:
                row, res = render(-1 - j, prompts[0], SEED0, "warm")
                if a.kind != "video":
                    import hashlib

                    import numpy as np
                    img = res["images"][0]
                    if isinstance(img, str):
                        import base64
                        import io

                        from PIL import Image
                        img = Image.open(io.BytesIO(base64.b64decode(img.split(",")[-1])))
                    row["sha"] = hashlib.sha256(np.asarray(img.convert("RGB")).tobytes()).hexdigest()[:24]
            else:
                row, res = render(-1 - j, prompts[-1 - j], SEED0 + 999 + j, "warm")
            rec["warm"].append(row)
            print("WARM", json.dumps(row), flush = True)
            save()
        for i in range(a.prompts):
            if a.same_seed:
                row, res = render(i, prompts[0], SEED0, "timed")
            else:
                row, res = render(i, prompts[i % len(prompts)], SEED0 + i, "timed")
            keep_media(row, res, i)
            rec["renders"].append(row)
            print("RENDER", json.dumps(row), flush = True)
            save()
        if os.environ.get("H3_LAYERCMP") == "1" and dits:
            rec["layercmp"] = layer_compare(torch, dits[0], lambda: engine.generate(
                prompt = prompts[0], seed = SEED0, **params), int(os.environ.get("H3_LAYERCMP_CALL", "2")))
            print("LAYERCMP", json.dumps(rec["layercmp"].get("by_kind")), flush = True)
            save()
        if a.prof_step >= 0 and dits:
            rec["prof"] = profile_render(torch, dits[0], a.prof_step,
                                         lambda: engine.generate(prompt = prompts[0], seed = SEED0 + 77, **params))
            print("PROF", json.dumps({k: v for k, v in rec["prof"].items() if k != "kernels"}), flush = True)
            save()
        rec["shapes"] = shapes
        try:
            st_end = engine.status() or {}
            rec["status_end"] = {k: st_end.get(k) for k in (
                "transformer_quant", "speed_mode", "speed_optims", "compiled", "compile", "precision",
                "attention_backend", "cuda_graphs")}
        except Exception as exc:  # noqa: BLE001
            rec["status_end"] = {"error": repr(exc)[:300]}
        rec["proc_end"] = proc_dump(dits)
        rec["flags_end"] = torch_flags()
        rec["dispatch_status"] = D.status(pipe) if D is not None else None
        rec["int8_stats"] = dict(I8.STATS)
        rec["qk_stats"] = dict(QK.STATS)
        rec["qk_shapes"] = qk_shapes
        rec["qk_verdicts"] = {str(kk): vv for kk, vv in QK._VERDICTS.items()}
        rec["qk_batch_verdicts"] = {str(kk): vv for kk, vv in getattr(QK, "_BATCH_VERDICTS", {}).items()}
        try:
            rec["race_report"] = RACE.report()
            rec["rdna_state_end"] = RDNA.state()
        except Exception as exc:  # noqa: BLE001
            rec["race_report"] = {"error": repr(exc)[:300]}
        rec["int8_status"] = I8.status(dits[0] if dits else None)
        try:
            rec["dit_devices"] = {type(d).__name__: sorted({str(p.device) for p in d.parameters()}) for d in dits}
            rec["route_cards"] = sorted({str(getattr(m.processor._attention_backend, "cards", None)) for d in dits
                                         for m in d.modules() if hasattr(getattr(m, "processor", None), "_attention_backend")})
        except Exception as exc:  # noqa: BLE001
            rec["dit_devices"] = repr(exc)[:200]
        save()
        if a.tf != "none":
            ref = Path(a.tf_ref)
            ref.mkdir(parents = True, exist_ok = True)
            tf = TeacherForcing(dits, a.tf, ref, int(params.get("steps") or 9), pipe)
            rec["tf_picks"] = tf.picks
            t_tf = time.perf_counter()
            for i in range(a.tf_prompts):
                tf.prompt = i
                tf.reset()
                try:
                    engine.generate(prompt = prompts[i % len(prompts)], seed = SEED0 + i, **params)
                except Exception as exc:  # noqa: BLE001
                    rec.setdefault("tf_errors", []).append(repr(exc)[:300])
                print("TF", i, "probed", tf.probed, flush = True)
                rec.setdefault("tf_probed", []).append(tf.probed)
            tf.close()
            rec["tf_s"] = round(time.perf_counter() - t_tf, 1)
            rec["tf_rows"] = tf.rows
        rec["i8_log"] = tap.lines[-200:]
        rec["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "error"
        rec["error"] = repr(exc)[:2000]
        rec["traceback"] = traceback.format_exc()[-6000:]
        print(rec["traceback"], flush = True)
    try:
        rec["i8_log"] = tap.lines[-200:]
    except Exception:  # noqa: BLE001
        pass
    save()
    print("ARM_DONE", a.tag, rec["verdict"], flush = True)
    sampler.stop_ev.set()
    os._exit(0 if rec["verdict"] == "ok" else 3)


if __name__ == "__main__":
    main()
