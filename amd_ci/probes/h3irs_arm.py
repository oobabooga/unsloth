"""One MiniMax-H3-Image process on --root's tree: load, --images renders (2048x2048, 6 steps, fixed prompts + seeds), a Stop in the
middle of a render, one more render, then unload; host and GPU memory sampled all along. Observes only."""
import argparse, base64, gc, hashlib, io, json, os, sys, threading, time, traceback
from pathlib import Path

GB = 1e9
ap = argparse.ArgumentParser()
for n in ("root", "out"):
    ap.add_argument("--" + n, required = True)
ap.add_argument("--quant", default = "")
ap.add_argument("--images", type = int, default = 4)
ap.add_argument("--stop", type = int, default = 1)
a = ap.parse_args()
root = str(Path(a.root).resolve())
sys.path.insert(0, root)
import psutil

PROMPTS = ["A lone lighthouse on a rocky cliff at sunset, dramatic clouds, crashing waves", "A street market sign that reads FRESH BREAD, warm morning light, people browsing",
           "Macro photograph of a dewdrop on a green leaf, soft bokeh", "A red vintage sports car on a coastal road, motion blur, cinematic",
           "An old library with tall wooden shelves and a reading cat, dust in the light", "A bowl of ramen with a soft egg, steam, top view, food photography",
           "A snowy mountain village at night under the northern lights", "A watercolor map of an imaginary island with small handwritten labels"]
me, rows, phase, stop = psutil.Process(), [], ["start"], threading.Event()


def rss():
    if os.name == "nt":
        m = me.memory_info()
        return {"private": m.private / GB, "wset": m.wset / GB}
    d = {}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile", "RssShmem", "VmHWM", "VmSwap"):
            d[k] = int(v.split()[0]) * 1024 / GB
    d["rss"] = d.get("RssAnon", 0) + d.get("RssFile", 0) + d.get("RssShmem", 0)
    return d


def sample():
    while not stop.is_set():
        vm = psutil.virtual_memory()
        t = sys.modules.get("torch"); g = {}
        try:
            if t is not None and t.cuda.is_initialized():
                f, tot = t.cuda.mem_get_info(); g = {"gpu_used": (tot - f) / GB, "torch_alloc": t.cuda.memory_allocated() / GB, "torch_reserved": t.cuda.memory_reserved() / GB}
        except Exception:  # noqa: BLE001
            pass
        rows.append(dict(phase = phase[0], avail = vm.available / GB, swap = psutil.swap_memory().used / GB, **rss(), **g))
        stop.wait(0.2)


def peaks(name):
    r = [x for x in rows if x["phase"] == name]
    out = {k: round(max(x.get(k, 0) for x in r), 2) for k in sorted({k for x in r for k in x}) if k not in ("phase", "avail")}
    return dict(out, avail_min = round(min(x["avail"] for x in r), 2)) if r else {}


threading.Thread(target = sample, daemon = True).start()
res = {"verdict": "error", "images": [], "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_H3_IMAGE")}}
try:
    import torch
    from core.inference import diffusion as D
    from core.inference import diffusion_minimax_h3_image as H

    assert str(Path(D.__file__).resolve()).startswith(root), D.__file__
    p0 = torch.cuda.get_device_properties(0)
    res["card"] = {"arch": getattr(p0, "gcnArchName", None), "total_gb": round(p0.total_memory / GB, 1), "torch": torch.__version__, "ram_gb": round(psutil.virtual_memory().total / GB, 1)}
    seen = []
    from huggingface_hub import file_download as fd

    real = fd.hf_hub_download
    b = D.DiffusionBackend()
    phase[0] = "load"
    t0 = time.time()
    kw = {"model_kind": "pipeline"}
    if a.quant:
        kw["transformer_quant"] = a.quant
    try:
        b.begin_load("MiniMaxAI/MiniMax-H3-Image", **kw)
        while True:
            p = b.load_progress() or {}
            if p.get("phase") == "ready" or (p.get("phase") in (None, "idle") and b.status().get("loaded")):
                break
            if p.get("phase") == "error":
                raise RuntimeError("LOAD " + str(p.get("error")))
            if time.time() - t0 > 5400:
                raise TimeoutError("load")
            time.sleep(0.5)
    except (RuntimeError, ValueError) as e:
        res.update(verdict = "refused_at_load", load_error = str(e)[:1200], load_s = round(time.time() - t0, 1))
        raise SystemExit
    res["load_s"] = round(time.time() - t0, 1)
    pipe = b._state.pipe
    st = b.status()
    res["status"] = {k: str(st.get(k))[:300] for k in ("transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "speed_optims", "attention_backend")}
    rep = getattr(pipe, "_unsloth_h3_report", None)
    res["report"] = {k: str(v)[:300] for k, v in (rep.as_dict() if rep is not None else {}).items() if k in ("layout", "transformer_quant", "plan_placement", "placement", "dit_resident_blocks", "plan_reasons", "quantized_linears", "speed", "dit_scheme_reason", "scheme_reason")}
    res["report_keys"] = sorted(rep.as_dict()) if rep is not None else []
    print("REPORT", json.dumps(res["report"]), json.dumps(res["status"]), flush = True)

    def render(i, tag = ""):
        t = time.time(); torch.cuda.reset_peak_memory_stats()
        r = b.generate(prompt = PROMPTS[i % 8], width = 2048, height = 2048, steps = 6, guidance = 1.0, seed = 20261222 + i)
        im = r["images"][0]
        if isinstance(im, dict):
            im = im.get("b64_json") or im.get("image") or im.get("data")
        if isinstance(im, str):
            from PIL import Image
            im = Image.open(io.BytesIO(base64.b64decode(im.split(",")[-1])))
        im = im.convert("RGB")
        im.save(Path(a.out).with_suffix(f".img{i}{tag}.png"))
        rec = {"i": i, "tag": tag, "s": round(time.time() - t, 2), "sha": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size, "extrema": im.getextrema(), "torch_peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2)}
        res["images"].append(rec); print("IMAGE", json.dumps(rec), flush = True)

    for i in range(a.images):
        phase[0] = f"img{min(i, 1)}"
        render(i)
    res["alloc_idle_gb"] = round(torch.cuda.memory_allocated() / GB, 3)
    if a.stop:
        phase[0] = "stop"
        n0 = len(res["images"]); got = []
        th = threading.Thread(target = lambda: got.append(_stopped()), daemon = True)

        def _stopped():
            try:
                b.generate(prompt = PROMPTS[0], width = 2048, height = 2048, steps = 6, guidance = 1.0, seed = 1)
                return "finished"
            except BaseException as e:  # noqa: BLE001
                return repr(e)[:200]

        th.start()
        t = time.time()
        while time.time() - t < 300 and th.is_alive():
            g = b.generate_progress() or {}
            if (g.get("step") or 0) >= 2:
                break
            time.sleep(0.05)
        res["stop"] = {"at": str({k: g.get(k) for k in ("step", "total", "phase")}), "cancelled": b.cancel_generate()}
        t = time.time(); th.join(300)
        gc.collect()
        res["stop"].update(end = got, wait_s = round(time.time() - t, 2), alloc_after_gb = round(torch.cuda.memory_allocated() / GB, 3))
        phase[0] = "after_stop"
        render(0, "_again")
        res["stop"]["alloc_idle_again_gb"] = round(torch.cuda.memory_allocated() / GB, 3)
    phase[0] = "unload"
    pipe = rep = None
    b.unload(); gc.collect(); torch.cuda.empty_cache()
    res["unload"] = {"alloc_gb": round(torch.cuda.memory_allocated() / GB, 4), "reserved_gb": round(torch.cuda.memory_reserved() / GB, 4), **{k: round(v, 2) for k, v in rss().items()}}
    res["verdict"] = "ok"
except SystemExit:
    pass
except BaseException as e:  # noqa: BLE001
    res["error"], res["traceback"] = repr(e)[:1500], traceback.format_exc()[-4000:]
stop.set()
res["peaks"] = {p: peaks(p) for p in dict.fromkeys(x["phase"] for x in rows)}
Path(a.out).write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")
print("ARM_RESULT", json.dumps({k: v for k, v in res.items() if k != "traceback"}, default = str)[:4000], flush = True)
os._exit(0)
