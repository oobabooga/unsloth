"""Starts Studio's run.py as a user does, with a thread that writes what the card holds (every process) and which HIP is loaded. argv: run.py, port. No Studio decision is changed; LEVEL only lowers short memory peaks of the 16-bit weights on this PC: 1 = the pitched weights are re-stored in 512 MiB steps, 2 = also torch's cache is given back before a prompt is encoded, 3 = weight pitch off."""
import json, os, runpy, sys, threading, time
LEVEL = int(os.environ.get("R19W_LEVEL", "0")); OUT = os.environ["R19W_SAMPLES"]
def watch():
    G = 2**30; f = open(OUT, "a", buffering=1); say = lambda **k: f.write(json.dumps({"t": time.time(), **k}) + "\n")
    try:
        while True:
            t = sys.modules.get("torch"); H = sys.modules.get("utils.hardware.hardware")
            if t is not None and H is not None and hasattr(t, "cuda") and hasattr(H, "_rocm_windows_hip_adapter_ids") and t.cuda.is_initialized(): break
            time.sleep(0.2)
        if LEVEL:
            import core.inference.diffusion_rocm_weight_pitch as P; P.RELEASE_EVERY_BYTES = 512 << 20
        if LEVEL >= 2:
            import core.inference.video_ltx25 as L
            for c in [c for c in vars(L).values() if isinstance(c, type) and "encode" in vars(c) and "_reply" in vars(c)]:
                def wrap(g=c.encode):
                    def enc(*a, **k):
                        t.cuda.empty_cache(); return g(*a, **k)
                    return enc
                c.encode = wrap(); say(wrapped=c.__name__)
        p = t.cuda.get_device_properties(0); luid = H._rocm_windows_hip_adapter_ids([0], [str(p.name)])[0][0]
        import psutil
        say(total=round(t.cuda.mem_get_info()[1] / G, 2), props=round(p.total_memory / G, 2), dlls=sorted({m.path[-110:] for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ("amdhip", "amd_comgr", "hiprtc"))}), level=LEVEL)
        while True:
            u = H._rocm_windows_adapter_memory_bytes(luid); say(used=None if u is None else round(u / G, 2)); time.sleep(0.4)
    except Exception as e: say(error=repr(e)[:400])
if __name__ == "__main__":  # the encoder and compile children import this file too
    threading.Thread(target=watch, daemon=True).start()
    rp = sys.argv[1]; sys.argv = [rp, "--api-only", "--host", "127.0.0.1", "--port", sys.argv[2]]; sys.path.insert(0, os.path.dirname(rp)); runpy.run_path(rp, run_name="__main__")
