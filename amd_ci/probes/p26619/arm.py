"""arm.py MODEL ARM OUT_DIR TAG: load on Auto, then single pictures and requests of 4 in turn. Runs in the tree of its arm (cwd)."""
import hashlib, json, logging, os, sys, time
from pathlib import Path
T0 = time.time(); sys.path.insert(0, os.getcwd()); model, arm, out, tag = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
import torch
from core.inference import diffusion as d, diffusion_attention as att
REPO, STEPS = {"z": ("Tongyi-MAI/Z-Image-Turbo", 8), "k4": ("unsloth/FLUX.2-klein-4B", 4), "f3": ("black-forest-labs/flux-3-image-klein", 16)}[model]
PROMPT = "a wooden rowing boat on a calm mountain lake at sunrise, pine trees and mist"
r = {"model": model, "arm": arm, "tree": str(Path(att.__file__).resolve().parents[2]), "change": hasattr(att, "_install_rocm_flash_rows"), "pics": []}; assert Path(r["tree"]) == Path(os.getcwd()).resolve(), r
save = lambda: (out / f"{tag}.json").write_text(json.dumps(r, indent = 1), encoding = "utf-8"); b = d.DiffusionBackend()
def others():
    try:
        busy = []; f = next(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
        for _ in range(4): time.sleep(0.05); busy.append(int(f.read_text()))
        return {"gpu_processes": len(list(Path("/sys/class/kfd/kfd/proc").glob("[0-9]*"))), "idle_load": min(busy)}
    except Exception as e: return {"unread": type(e).__name__}
def pic(name, n, seed, guidance = None):
    torch.cuda.synchronize(); around = others(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
    im = b.generate(prompt = PROMPT, width = 1024, height = 1024, steps = STEPS, seed = seed, batch_size = n, **({} if guidance is None else {"guidance": guidance}))["images"]; dt = time.perf_counter() - t; assert len(im) == n
    x = {"name": name, "n": n, "per_picture_s": round(dt / n, 3), "peak_mib": torch.cuda.max_memory_allocated() >> 20, "px": [hashlib.sha256(i.convert("RGB").tobytes()).hexdigest()[:12] for i in im], **around}
    if not name.startswith("warm"): [i.save(out / f"{tag}_{name}_{k}.png") for k, i in enumerate(im)]
    r["pics"].append(x); print("PIC", tag, json.dumps(x), flush = True); save()
def main():
    t = time.time(); b.begin_load(repo_id = REPO, model_kind = "pipeline")
    while (q := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(0.2)
    if q["phase"] == "error": raise RuntimeError(str(q)[:800])
    s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("dtype", "transformer_quant", "attention_backend", "speed_mode", "offload_policy", "request_batching")}; print("STATUS", json.dumps(r["status"], default = str), flush = True)
    SHAPES = {}
    import flash_attn.flash_attn_interface as fi
    inner = fi.flash_attn_gpu.fwd; from collections import Counter; cnt = Counter()
    def seen(q, *x, **k): cnt[tuple(q.shape[:2])] += 1; return inner(q, *x, **k)
    seen._unsloth_rocm_flash_rows = True; fi.flash_attn_gpu.fwd = seen
    for name, n, seed, g in (("warm0", 1, 1, 4.0), ("warm1", 1, 2, 4.0), ("g0", 1, 100, 4.0), ("g1", 1, 101, 4.0), ("gb", 2, 100, 4.0), ("p0", 1, 100, None), ("pb", 2, 100, None)):
        cnt.clear(); pic(name, n, seed, g); r["pics"][-1]["flash_calls"] = {str(k): v for k, v in cnt.items()}
    r["admissions"] = {str(k): v for k, v in att.ROCM_FLASH_ADMISSIONS.items()}; r["done"] = True; save()
try: main()
except BaseException:
    import traceback
    r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); sys.stdout.flush(); os._exit(5)
sys.stdout.flush(); os._exit(0)
