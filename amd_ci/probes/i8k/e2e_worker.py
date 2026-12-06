"""One Studio load in this process from one checkout, then timed renders: warm-up renders at a few steps, five
prompts one at a time (N=1), optionally one 4-prompt batch (N=4). Per render: wall time, encode time (generate start
to the first finished step, minus one step), denoise s/step (first to last finished step, from Studio's own
progress counter, polled), PNG + md5. Observes only; JSON to --out, rewritten after every render."""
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
ap.add_argument("--quant", required = True, choices = ["int8", "bf16"])
ap.add_argument("--te", default = None, help = "text_encoder_quant (None = Studio's choice)")
ap.add_argument("--steps", type = int, required = True)
ap.add_argument("--guidance", type = float, required = True)
ap.add_argument("--prompts", required = True, help = "JSON file: [{id, prompt, seed}]")
ap.add_argument("--n1", type = int, default = 5)
ap.add_argument("--n4", action = "store_true")
ap.add_argument("--warm", type = int, default = 3)
ap.add_argument("--warm-steps", type = int, default = 3)
ap.add_argument("--home", required = True)
ap.add_argument("--img-dir", required = True)
ap.add_argument("--out", required = True)
a = ap.parse_args()
os.environ["UNSLOTH_STUDIO_HOME"] = a.home
os.makedirs(a.home, exist_ok = True)
os.makedirs(a.img_dir, exist_ok = True)
sys.path.insert(0, a.backend)
res = {"model": a.model, "quant": a.quant, "te": a.te, "steps": a.steps, "guidance": a.guidance, "renders": [],
       "errors": [], "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}


def dump():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1)


prompts = json.load(open(a.prompts, encoding = "utf-8"))


class Poll:
    """Polls ``generate_progress`` every 2 ms: when each finished-step count was first seen."""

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
            # pixel md5 (PNG bytes can differ in metadata)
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


def render(eng, tag, timed, **kw):
    import torch
    poll = Poll(eng)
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
    rec = {"tag": tag, "timed": timed, "wall_s": round(t1 - t0, 3), "steps": steps,
           "batch": len(kw.get("prompts") or []) or 1}
    done = sorted(k for k in seen if k >= 1)
    if done and done[-1] > done[0]:
        rec["s_per_step"] = round((seen[done[-1]] - seen[done[0]]) / (done[-1] - done[0]), 4)
        rec["first_step_done_s"] = round(seen[done[0]], 3)
        rec["encode_s"] = round(seen[done[0]] - done[0] * rec["s_per_step"], 3)
        rec["after_last_step_s"] = round(rec["wall_s"] - seen[done[-1]], 3)
        rec["steps_seen"] = len(done)
    rec["images"] = save_images(r.get("images"), tag)
    rec["transformer_quant"] = r.get("transformer_quant")
    rec["text_encoder_quant"] = r.get("text_encoder_quant")
    res["renders"].append(rec)
    dump()
    return rec


try:
    import torch
    from core.inference.diffusion import DiffusionBackend
    import core.inference.diffusion as D
    res["module_file"] = D.__file__
    eng = DiffusionBackend()
    kw = {"transformer_quant": "int8" if a.quant == "int8" else "off"}
    if a.te:
        kw["text_encoder_quant"] = a.te
    t0 = time.time()
    eng.begin_load(a.model, local_files_only = False, **kw)
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            raise RuntimeError(p.get("error"))
        if time.time() - t0 > 3600:
            raise TimeoutError(str(p))
        time.sleep(0.5)
    res["load_s"] = round(time.time() - t0, 1)
    st = eng.status() or {}
    res["status"] = {k: st.get(k) for k in ("transformer_quant", "attention_backend", "speed_mode",
                                             "text_encoder_quant", "family", "resolved", "int8_attention")}
    try:
        from core.inference import diffusion_native_w8a8_rdna as R
        res["rdna_state_after_load"] = R.state()
    except Exception as e:  # noqa: BLE001
        res["rdna_state_after_load"] = repr(e)
    dump()
    base = dict(width = 1024, height = 1024, guidance = a.guidance)
    p0 = prompts[0]
    for i in range(a.warm):
        render(eng, f"warm{i}", False, prompt = p0["prompt"], seed = 1000 + i, steps = a.warm_steps, **base)
    for p in prompts[:a.n1]:
        render(eng, f"n1_{p['id']}", True, prompt = p["prompt"], seed = int(p["seed"]), steps = a.steps, **base)
    if a.n4:
        four = prompts[:4]
        render(eng, "warm_n4", False, prompts = [p["prompt"] for p in four], seeds = [int(p["seed"]) for p in four],
               prompt = four[0]["prompt"], steps = a.warm_steps, **base)
        render(eng, "n4", True, prompts = [p["prompt"] for p in four], seeds = [int(p["seed"]) for p in four],
               prompt = four[0]["prompt"], steps = a.steps, **base)
    try:
        from core.inference import diffusion_native_w8a8_rdna as R
        res["rdna_state"] = R.state()
        res["rdna_race"] = R.race_report()
        from core.inference import diffusion_int8_gemm as G
        res["int8_gemm_calls"] = G.call_count()
    except Exception as e:  # noqa: BLE001
        res["rdna_state"] = repr(e)
    try:
        from core.inference import diffusion_flux_convrot_fused as FF
        res["flux_fused_calls"] = {k: v[0] for k, v in FF._CALLS.items()}
    except Exception as e:  # noqa: BLE001
        res["flux_fused_calls"] = repr(e)
    res["max_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["done"] = True
except Exception:  # noqa: BLE001
    res["errors"].append(traceback.format_exc()[-4000:])
dump()
