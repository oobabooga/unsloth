"""arm.py MODEL ARM OUT_DIR TAG. f3 = FLUX.3 klein, a request of 4 against singles; z = Z-Image with guidance (two rows per step); w = Wan 2.2 5B, the same seed twice while the decoder kernels are missing / there / off."""
import hashlib, io, json, logging, os, sys, time
from pathlib import Path
IMG = {"f3": ("black-forest-labs/flux-3-image-klein", 16), "z": ("Tongyi-MAI/Z-Image-Turbo", 8)}
PROMPT = "a wooden rowing boat on a calm mountain lake at sunrise, pine trees and mist"
def run():
    sys.path.insert(0, os.getcwd()); model, arm, out, tag = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    logging.basicConfig(level = logging.INFO, format = "%(asctime)s %(name)s %(message)s", stream = sys.stdout)
    import torch
    from core.inference import diffusion as d, diffusion_attention as att
    r = {"model": model, "arm": arm, "tree": str(Path(att.__file__).resolve().parents[2]), "change": hasattr(att, "_install_rocm_flash_rows"), "pics": [], "clips": []}; assert Path(r["tree"]) == Path(os.getcwd()).resolve(), r
    import importlib.metadata as md
    r["versions"] = {}
    for k in ("torch", "diffusers", "transformers", "peft", "torchao", "triton", "triton-windows"):
        try: r["versions"][k] = md.version(k)
        except md.PackageNotFoundError: pass
    print("STATUS versions", json.dumps(r["versions"]), flush = True)
    save = lambda: (out / f"{tag}.json").write_text(json.dumps(r, indent = 1, default = str), encoding = "utf-8")
    def others():
        try:
            busy = []; f = next(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
            for _ in range(4): time.sleep(0.05); busy.append(int(f.read_text()))
            return {"gpu_processes": len(list(Path("/sys/class/kfd/kfd/proc").glob("[0-9]*"))), "idle_load": min(busy)}
        except Exception as e: return {"unread": type(e).__name__}
    def load(b, **kw):
        t = time.time(); b.begin_load(**kw)
        while (q := b.load_progress()).get("phase") not in ("ready", "error"): time.sleep(0.2)
        if q["phase"] == "error": raise RuntimeError(str(q)[:800])
        s = b.status(); r["load_s"] = round(time.time() - t, 1); r["status"] = {k: s.get(k) for k in ("dtype", "transformer_quant", "attention_backend", "speed_mode", "offload_policy", "request_batching", "speed_optims")}; print("STATUS", json.dumps(r["status"], default = str), flush = True); save()
    def images():
        b = d.DiffusionBackend(); repo, steps = IMG[model]; load(b, repo_id = repo, model_kind = "pipeline")
        if arm == "fetch": return
        extra = {"guidance": 4.0} if model == "z" else {}
        def pic(name, n, seed):
            torch.cuda.synchronize(); around = others(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
            im = b.generate(prompt = PROMPT, width = 1024, height = 1024, steps = steps, seed = seed, batch_size = n, **extra)["images"]; dt = time.perf_counter() - t; assert len(im) == n
            x = {"name": name, "n": n, "per_picture_s": round(dt / n, 3), "peak_mib": torch.cuda.max_memory_allocated() >> 20, "px": [hashlib.sha256(i.convert("RGB").tobytes()).hexdigest()[:12] for i in im], **around}
            if not name.startswith("warm"): [i.save(out / f"{tag}_{name}_{k}.png") for k, i in enumerate(im)]
            r["pics"].append(x); print("PIC", tag, json.dumps(x), flush = True); save()
        plan = (("warm0", 1, 1), ("s0", 1, 100), ("s1", 1, 101), ("s2", 1, 102)) if model == "z" else (("warm0", 1, 1), ("warm4", 4, 3), ("s0", 1, 100), ("b0", 4, 100), ("s1", 1, 101), ("s2", 1, 102), ("b1", 4, 100), ("s3", 1, 103))
        for p in plan: pic(*p)
        r["admissions"] = {str(k): v for k, v in att.ROCM_FLASH_ADMISSIONS.items()}
    def video():
        from core.inference import video as v, diffusion_vae_prebuild as pre
        b = v.VideoBackend(); load(b, repo_id = "unsloth/Wan2.2-TI2V-5B-GGUF", model_kind = "gguf", gguf_filename = "Wan2.2-TI2V-5B-Q4_K_M.gguf"); loaded = time.time()
        if arm == "fetch": return
        from core.inference import diffusion_rocm_triton_conv3d as c3
        import av
        state = lambda: {"since_load_s": round(time.time() - loaded, 1), "child_runs": bool(c3._PB.get("live")), "ready": len(c3._READY), "pending": len(c3._PENDING), "counts": dict(c3.COUNTS)}
        r["at_load"] = state(); print("KERNELS", tag, json.dumps(r["at_load"]), flush = True)
        def wait():
            t = time.time()
            while (c3._PB.get("live") or c3._PENDING) and time.time() - t < 900: time.sleep(0.5)
            c3._refresh(force = True); x = {"waited_s": round(time.time() - t, 1), **state()}; r.setdefault("waits", []).append(x); print("WAIT", tag, json.dumps(x), flush = True); save()
        def clip(name):
            before = state(); c3.reset_counts(); t = time.perf_counter()
            q = b.generate(prompt = PROMPT, width = 1280, height = 704, num_frames = 49, steps = 4, guidance = 1.0, seed = 1234); dt = time.perf_counter() - t
            p = out / f"{tag}_{name}.mp4"; p.write_bytes(q["mp4_bytes"]); h, n = hashlib.sha256(), 0
            with av.open(str(p)) as f:
                for x in f.decode(video = 0): h.update(x.to_ndarray(format = "rgb24").tobytes()); n += 1
            x = {"name": name, "s": round(dt, 2), "frames": n, "px": h.hexdigest()[:16], "before": before, "after": state()}; r["clips"].append(x); print("CLIP", tag, json.dumps(x), flush = True); save()
        if arm == "held": wait()
        clip("c0")
        if arm != "off": wait()
        clip("c1")
        if arm == "cold": clip("c2")
        pre.cancel_all()
    try:
        images() if model in IMG else video()
        r["done"] = True; save(); rc = 0
    except BaseException:
        import traceback
        r["error"] = traceback.format_exc()[-1800:]; save(); traceback.print_exc(); rc = 5
    sys.stdout.flush(); os._exit(rc)
if __name__ == "__main__": run()
