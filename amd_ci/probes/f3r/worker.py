"""One Studio FLUX.3 Klein int8 load (``--speed``) in this process from one checkout, then: warm-up renders, one
counted render (RDNA rotq / int8 GEMM launches and the ConvRot sharing census per render), and ``--timed`` renders of
one prompt + seed at 1024. ``--toggle`` (head): the timed renders alternate shared quant ON / OFF (ON, OFF, ON, ...)
in this one process, OFF = ``diffusion_flux_convrot_fused.uninstall()`` (exactly base's eager forwards), ON =
``install_eager_rdna``. Per render: wall, s/step (Studio's own progress counter, polled), PNG + pixel md5.
Observes only; JSON to --out, rewritten after every render."""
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
ap.add_argument("--model", required = True)
ap.add_argument("--speed", required = True)
ap.add_argument("--steps", type = int, required = True)
ap.add_argument("--guidance", type = float, required = True)
ap.add_argument("--prompts", required = True)
ap.add_argument("--timed", type = int, default = 6)
ap.add_argument("--warm", type = int, default = 2)
ap.add_argument("--warm-steps", type = int, default = 3)
ap.add_argument("--toggle", action = "store_true")
ap.add_argument("--size", type = int, default = 1024)
ap.add_argument("--target", choices = ("rope", "qk"), default = "rope")
ap.add_argument("--quant", default = "int8")
ap.add_argument("--home", required = True)
ap.add_argument("--img-dir", required = True)
ap.add_argument("--out", required = True)
a = ap.parse_args()
os.environ["UNSLOTH_STUDIO_HOME"] = a.home
os.makedirs(a.home, exist_ok = True)
os.makedirs(a.img_dir, exist_ok = True)
sys.path.insert(0, a.backend)
res = {"model": a.model, "target": a.target, "quant": a.quant, "speed": a.speed, "steps": a.steps, "toggle": a.toggle, "renders": [], "counted": {},
       "errors": [], "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}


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


def ff_counts():
    out = {}
    try:
        from core.inference import diffusion_flux3_rope as FR
        out["flux3_rope"] = int(FR.call_count())
    except Exception as e:  # noqa: BLE001
        out["flux3_rope_error"] = repr(e)[:200]
    try:
        from core.inference import diffusion_flux3_qk_rope as QR
        out["qk_fused"], out["qk_stock"] = int(QR.STATS["fused"]), int(QR.STATS["stock"])
    except Exception as e:  # noqa: BLE001
        out["qk_error"] = repr(e)[:200]
    try:
        from core.inference import diffusion_flux_convrot_fused as FF
        out.update({f"ff_{k}": v for k, v in FF.call_counts().items() if isinstance(v, int)})
    except Exception:  # noqa: BLE001
        pass
    return out


def render(eng, tag, timed, mode = None, **kw):
    import torch
    poll = Poll(eng)
    c0 = ff_counts()
    torch.cuda.synchronize()
    poll.t.start()
    t0 = time.perf_counter()
    r = eng.generate(**kw)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    poll.stop.set()
    poll.t.join()
    c1 = ff_counts()
    steps = kw["steps"]
    seen = {k: v - t0 for k, v in poll.seen.items()}
    rec = {"tag": tag, "timed": timed, "mode": mode, "wall_s": round(t1 - t0, 3), "steps": steps}
    done = sorted(k for k in seen if k >= 1)
    if done and done[-1] > done[0]:
        rec["s_per_step"] = round((seen[done[-1]] - seen[done[0]]) / (done[-1] - done[0]), 4)
        rec["steps_seen"] = len(done)
    try:
        rec["ff_delta"] = {k: c1[k] - c0[k] for k in c1 if isinstance(c1[k], int)}
    except Exception:  # noqa: BLE001
        rec["ff_delta"] = None
    rec["images"] = save_images(r.get("images"), tag)
    rec["transformer_quant"] = r.get("transformer_quant")
    res["renders"].append(rec)
    dump()
    return rec


def transformer_of(eng):
    return eng._state.pipe.transformer


def set_shared(eng, on):
    """OFF: base's forward (the patch restored); ON: the head's load-time install, re-run."""
    if a.target == "qk":
        from core.inference import diffusion_flux3_qk_rope as QR
        if on:
            return QR.install_for_pipe(eng._state.pipe, "cuda") > 0
        QR.uninstall()
        return qk_installed(eng)
    from core.inference import diffusion_flux3_rope as FR
    if on:
        return FR.install("cuda")
    FR.uninstall()
    return FR.is_installed()


def qk_installed(eng):
    from core.inference import diffusion_flux3_qk_rope as QR
    n = 0
    for m in transformer_of(eng).modules():
        proc = getattr(m, "processor", None)
        if proc is not None and (QR.is_qk_processor(proc) or QR.is_qk_processor(getattr(proc, "_unsloth_stock", None))):
            n += 1
    return n


def counted(eng, label, base):
    """One short untimed render; the fused RoPE launches it made."""
    rec = render(eng, f"count_{label}", False, mode = label, steps = a.warm_steps, **base)
    d = rec.get("ff_delta") or {}
    res["counted"][label] = {"rope": d.get("flux3_rope"), "qk_fused": d.get("qk_fused"), "qk_stock": d.get("qk_stock"), "steps": a.warm_steps,
                             "ff_delta": rec.get("ff_delta"), "md5": [i.get("md5") for i in rec["images"]]}
    dump()


try:
    import torch
    from core.inference.diffusion import DiffusionBackend
    import core.inference.diffusion as D
    res["module_file"] = D.__file__
    eng = DiffusionBackend()
    t0 = time.time()
    eng.begin_load(a.model, local_files_only = False, transformer_quant = a.quant, text_encoder_quant = "int8",
                   speed_mode = a.speed)
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            raise RuntimeError(p.get("error"))
        if time.time() - t0 > 3000:
            raise TimeoutError(str(p))
        time.sleep(0.5)
    res["load_s"] = round(time.time() - t0, 1)
    st = eng.status() or {}
    res["status"] = {k: st.get(k) for k in ("transformer_quant", "attention_backend", "speed_mode",
                                             "text_encoder_quant", "family")}
    try:
        steps = (((st.get("resolved") or {}).get("speed_mode") or {}).get("steps")) or []
        res["patch_steps"] = {s["step"]: s for s in steps if "flux" in str(s.get("step")) or "rope" in str(s.get("step"))}
    except Exception as e:  # noqa: BLE001
        res["patch_steps"] = repr(e)
    try:
        from core.inference import diffusion_flux3_rope as FR
        res["rope_installed"] = FR.is_installed()
        res["rope_wanted"] = FR.wanted("cuda")
        res["qk_processors"] = qk_installed(eng)
        res["installed_after_load"] = res["rope_installed"] if a.target == "rope" else res["qk_processors"] > 0
        tr = transformer_of(eng)
        res["transformer_class"] = type(tr).__name__
        try:
            from core.inference import diffusion_int8_gemm as G
            res["rdna_native_linears"] = sum(1 for m in tr.modules() if G.rdna_native_rotated(m))
        except Exception as e:  # noqa: BLE001
            res["rdna_native_linears"] = repr(e)[:200]
        try:
            import triton
            res["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            res["triton"] = repr(e)[:200]
        res["torch"] = torch.__version__
        res["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    except Exception as e:  # noqa: BLE001
        res["installed_after_load"] = repr(e)[:300]
    dump()
    p0 = prompts[0]
    base = dict(width = a.size, height = a.size, guidance = a.guidance, prompt = p0["prompt"], seed = int(p0["seed"]))
    for i in range(a.warm):
        render(eng, f"warm{i}", False, steps = a.warm_steps, **base)
    default_on = bool(res.get("installed_after_load"))
    counted(eng, "on" if default_on else "default", base)
    if a.toggle:
        res["toggle_off"] = set_shared(eng, False)
        counted(eng, "off", base)
        res["toggle_on"] = bool(set_shared(eng, True))
        counted(eng, "on_again", base)
    for i in range(a.timed):
        mode = None
        if a.toggle:
            mode = "on" if i % 2 == 0 else "off"
            set_shared(eng, mode == "on")
        render(eng, f"t{i}_{mode or 'default'}", True, mode = mode, steps = a.steps, **base)
    if a.toggle:
        set_shared(eng, True)
    res["ff_total"] = ff_counts()
    try:
        from core.inference import diffusion_flux3_qk_rope as QR
        res["qk_verdicts"] = {repr(k): v for k, v in QR._VERDICTS.items()}
    except Exception as e:  # noqa: BLE001
        res["qk_verdicts"] = repr(e)[:200]
    res["max_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["done"] = True
except Exception:  # noqa: BLE001
    res["errors"].append(traceback.format_exc()[-4000:])
dump()
