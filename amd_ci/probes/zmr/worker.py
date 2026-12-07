"""One Studio int8 load of Z-Image-Turbo or MOSS-Image (``--speed``) in this process from one checkout, then: warm-up
renders, ``--timed`` renders of one prompt + seed, and one counted render (RDNA rotq / int8 GEMM launches and shared
groups (``diffusion_int8_gemm._rdna_shared`` calls that ran) per render; eager loads count before the timed renders,
compiled loads after them so the counting wrappers cannot touch the timed graphs). ``--toggle`` (head, eager): the
timed renders alternate the shared quant ON / OFF (ON, OFF, ON, ...) in this one process: OFF = the load-time install
undone (exactly base's eager forwards), ON = ``install_eager_rdna`` again. Per render: wall, s/step (Studio's own
progress counter, polled), PNG + pixel md5. Static census after load: native RDNA W8A8 Linears and the modules / blocks
whose projections share one act quant. Observes only; JSON to --out, rewritten after every render."""
import argparse
import hashlib
import io
import json
import os
import sys
import threading
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required = True)
ap.add_argument("--family", required = True, choices = ("zimage", "moss"))
ap.add_argument("--model", required = True)
ap.add_argument("--speed", required = True)
ap.add_argument("--steps", type = int, required = True)
ap.add_argument("--guidance", type = float, required = True)
ap.add_argument("--width", type = int, default = 1024)
ap.add_argument("--height", type = int, default = 1024)
ap.add_argument("--prompts", required = True)
ap.add_argument("--timed", type = int, default = 4)
ap.add_argument("--warm", type = int, default = 1)
ap.add_argument("--warm-steps", type = int, default = 3)
ap.add_argument("--te-quant", default = None)
ap.add_argument("--toggle", action = "store_true")
ap.add_argument("--home", required = True)
ap.add_argument("--img-dir", required = True)
ap.add_argument("--out", required = True)
a = ap.parse_args()
os.environ["UNSLOTH_STUDIO_HOME"] = a.home
os.makedirs(a.home, exist_ok = True)
os.makedirs(a.img_dir, exist_ok = True)
sys.path.insert(0, a.backend)
res = {"family": a.family, "model": a.model, "speed": a.speed, "steps": a.steps, "toggle": a.toggle,
       "size": [a.width, a.height], "renders": [], "counted": {}, "errors": [],
       "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}
SPEC = {"zimage": "zimage_fused", "moss": "moss_fused"}[a.family]


def dump():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1)


prompts = json.load(open(a.prompts, encoding = "utf-8"))


class Poll:
    def __init__(self, eng):
        self.eng, self.seen, self.stop = eng, {}, threading.Event()
        self.t = threading.Thread(target = self.run, daemon = True)

    def run(self):
        while not self.stop.is_set():
            try:
                p = self.eng.generate_progress()
                if p.get("active"):
                    st = int(p.get("step") or 0)
                    if st not in self.seen:
                        self.seen[st] = time.perf_counter()
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.002)


def save_images(images, tag):
    out = []
    for i, im in enumerate(images or []):
        try:
            if hasattr(im, "save"):
                buf = io.BytesIO()
                im.save(buf, format = "PNG")
                data = buf.getvalue()
            elif isinstance(im, (bytes, bytearray)):
                data = bytes(im)
            else:
                import base64
                s = str(im)
                data = base64.b64decode(s.split(",", 1)[1] if s.startswith("data:") else s)
            name = f"{tag}_{i}.png"
            with open(os.path.join(a.img_dir, name), "wb") as f:
                f.write(data)
            try:
                from PIL import Image
                px = Image.open(io.BytesIO(data)).convert("RGB").tobytes()
                md5 = hashlib.md5(px).hexdigest()
            except Exception:  # noqa: BLE001
                md5 = hashlib.md5(data).hexdigest()
            out.append({"file": name, "md5": md5})
        except Exception as e:  # noqa: BLE001
            out.append({"error": repr(e)[:200]})
    return out


def dynamo_snapshot():
    """torch._dynamo counters (graphs compiled, frames, graph breaks, recompiles); a render that adds none ran the
    graphs compiled before it (or none at all: see compiled_modules)."""
    try:
        from torch._dynamo.utils import counters
        return {"unique_graphs": int(counters["stats"].get("unique_graphs", 0)),
                "calls_captured": int(counters["stats"].get("calls_captured", 0)),
                "frames_total": int(counters["frames"].get("total", 0)),
                "graph_breaks": int(sum(counters["graph_break"].values())),
                "recompiles": int(sum(counters["recompiles"].values())) if "recompiles" in counters else 0}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:120]}


def compiled_modules(tr):
    try:
        return sum(1 for m in tr.modules() if getattr(m, "_compiled_call_impl", None) is not None)
    except Exception:  # noqa: BLE001
        return None


def render(eng, tag, timed, mode = None, **kw):
    import torch
    poll = Poll(eng)
    d0 = dynamo_snapshot()
    torch.cuda.synchronize()
    poll.t.start()
    t0 = time.perf_counter()
    r = eng.generate(**kw)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    poll.stop.set()
    poll.t.join()
    steps = kw["steps"]
    seen = {k: v - t0 for k, v in poll.seen.items()}
    rec = {"tag": tag, "timed": timed, "mode": mode, "wall_s": round(t1 - t0, 3), "steps": steps}
    d1 = dynamo_snapshot()
    rec["dynamo_delta"] = {k: d1[k] - d0[k] for k in d1 if isinstance(d1.get(k), int) and isinstance(d0.get(k), int)}
    try:
        rec["compiled_modules"] = compiled_modules(transformer_of(eng))
    except Exception:  # noqa: BLE001
        rec["compiled_modules"] = None
    done = sorted(k for k in seen if k >= 1)
    if done and done[-1] > done[0]:
        rec["s_per_step"] = round((seen[done[-1]] - seen[done[0]]) / (done[-1] - done[0]), 4)
        rec["steps_seen"] = len(done)
    rec["images"] = save_images(r.get("images"), tag)
    rec["transformer_quant"] = r.get("transformer_quant")
    res["renders"].append(rec)
    dump()
    return rec


def transformer_of(eng):
    return eng._state.pipe.transformer


def census(tr):
    """Native RDNA W8A8 Linears, and the groups that share one act quant (eager records / compile-path records)."""
    from core.inference import diffusion_int8_gemm as G
    out = {"rdna_native": sum(1 for m in tr.modules() if G.rdna_native_rotated(m))}
    if a.family == "zimage":
        import importlib

        from core.inference import diffusion_zimage_fused as Z
        cls = importlib.import_module(Z._MODULE).ZSingleStreamAttnProcessor
        call = cls.__dict__.get("__call__")
        out["processor_patched"] = bool(getattr(call, "__unsloth_zimage_fused__", False))
        out["shared_qkv"] = Z._shared_count(tr, cls)
        out["shared_ff"] = Z._ff_count(tr)
        out["has_install_eager_rdna"] = hasattr(Z, "install_eager_rdna")
    else:
        from core.inference import diffusion_moss_fused as M
        from core.inference import diffusion_moss_image as MI
        blocks = M._blocks(tr)
        out["blocks"] = len(blocks)
        out["compile_shared_qkv"] = sum(MI.SHARED_QKV_ATTR in b.__dict__ for b in blocks)
        attr = getattr(MI, "EAGER_SHARED_QKV_ATTR", None)
        out["eager_shared_qkv"] = sum(attr in b.__dict__ for b in blocks) if attr else 0
        out["has_install_eager_rdna"] = hasattr(M, "install_eager_rdna")
    return out


def set_shared(eng, on):
    """OFF: base's eager forwards (the load-time install undone); ON: the head's load-time install, re-run."""
    tr = transformer_of(eng)
    if a.family == "zimage":
        from core.inference import diffusion_zimage_fused as Z
        if on:
            return Z.install_eager_rdna(tr)
        Z.uninstall()
        return census(tr)
    from core.inference import diffusion_moss_fused as M
    if on:
        return M.install_eager_rdna(tr)
    M.uninstall_eager_rdna(tr)
    return census(tr)


def counted(eng, label, base):
    """One short render with the RDNA rotq / GEMM launches and the shared groups counted (wrappers around the module
    functions the Linears and the shared path call; untimed). Compiled graphs call what they captured, so on a
    compiled load these count the eager calls plus any retrace."""
    from core.inference import diffusion_int8_gemm as G
    from core.inference import diffusion_native_w8a8_rdna as R
    n = {"rotq": 0, "mm": 0, "shared": 0}
    rotq0, mm0, sh0 = R.rotq, R.w8a8_mm, G._rdna_shared

    def rotq(*x, **k):
        n["rotq"] += 1
        return rotq0(*x, **k)

    def mm(*x, **k):
        n["mm"] += 1
        return mm0(*x, **k)

    def sh(*x, **k):
        r = sh0(*x, **k)
        n["shared"] += r is not None
        return r

    R.rotq, R.w8a8_mm, G._rdna_shared = rotq, mm, sh
    try:
        rec = render(eng, f"count_{label}", False, mode = label, steps = a.warm_steps, **base)
    finally:
        R.rotq, R.w8a8_mm, G._rdna_shared = rotq0, mm0, sh0
    res["counted"][label] = {**n, "steps": a.warm_steps, "md5": [i.get("md5") for i in rec["images"]]}
    dump()


try:
    import torch
    from core.inference.diffusion import DiffusionBackend
    import core.inference.diffusion as D
    res["module_file"] = D.__file__
    res["torch"] = torch.__version__
    kw = {"transformer_quant": "int8", "speed_mode": a.speed, "model_kind": "pipeline"}
    if a.te_quant:
        kw["text_encoder_quant"] = a.te_quant
    t0 = time.time()
    res["load_attempts"] = []
    for attempt in range(3):
        eng = DiffusionBackend()
        eng.begin_load(a.model, local_files_only = False, **kw)
        err = None
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                err = str(p.get("error"))
                break
            if time.time() - t0 > 3000:
                raise TimeoutError(str(p))
            time.sleep(0.5)
        res["load_attempts"].append(err or "ready")
        if err is None:
            break
        # Windows: a parallel prefetch can hit a locked hub refs file (Errno 13); the files it has are reused
        if attempt == 2 or not ("Errno 13" in err or "PermissionError" in err):
            raise RuntimeError(err)
        try:
            eng.unload()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(10)
    res["load_s"] = round(time.time() - t0, 1)
    st = eng.status() or {}
    res["status"] = {k: st.get(k) for k in ("transformer_quant", "attention_backend", "speed_mode",
                                             "text_encoder_quant", "family", "offload", "memory_mode")}
    try:
        steps = (((st.get("resolved") or {}).get("speed_mode") or {}).get("steps")) or []
        res["patch_steps"] = {s["step"]: s for s in steps if SPEC in str(s.get("step"))
                              or "compile" in str(s.get("step"))}
    except Exception as e:  # noqa: BLE001
        res["patch_steps"] = repr(e)
    try:
        tr = transformer_of(eng)
        res["census_load"] = census(tr)
        res["linear_types"] = sorted({type(m).__name__ for m in tr.modules() if hasattr(m, "in_features")})
    except Exception as e:  # noqa: BLE001
        res["census_load"] = repr(e)
    dump()
    p0 = prompts[0]
    base = dict(width = a.width, height = a.height, guidance = a.guidance, prompt = p0["prompt"],
                seed = int(p0["seed"]))
    for i in range(a.warm):
        render(eng, f"warm{i}", False, steps = a.warm_steps, **base)
    try:
        from torch._dynamo.utils import counters
        res["graph_break_reasons"] = dict(sorted(counters["graph_break"].items(), key = lambda kv: -kv[1])[:8])
    except Exception as e:  # noqa: BLE001
        res["graph_break_reasons"] = repr(e)[:120]
    eager = a.speed == "eager"
    if eager:
        counted(eng, "default", base)
        if a.toggle:
            res["toggle_off"] = set_shared(eng, False)
            counted(eng, "off", base)
            res["toggle_on"] = set_shared(eng, True)
            counted(eng, "on_again", base)
    for i in range(a.timed):
        mode = None
        if a.toggle:
            mode = "on" if i % 2 == 0 else "off"
            set_shared(eng, mode == "on")
        render(eng, f"t{i}_{mode or 'default'}", True, mode = mode, steps = a.steps, **base)
    if a.toggle:
        set_shared(eng, True)
    try:
        res["census_end"] = census(transformer_of(eng))
    except Exception as e:  # noqa: BLE001
        res["census_end"] = repr(e)
    if not eager:
        counted(eng, "after_timed", base)
    try:
        from core.inference import diffusion_native_w8a8_rdna as R
        res["rdna_state"] = R.state()
    except Exception as e:  # noqa: BLE001
        res["rdna_state"] = repr(e)
    res["max_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["done"] = True
except Exception:  # noqa: BLE001
    res["errors"].append(traceback.format_exc()[-4000:])
dump()
