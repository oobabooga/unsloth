"""Studio's run.py with torch memory lines: PEAK (allocated, reserved, highest of each) and PAD for the weight padding.
R18Y_OOM=1: torch may take only 100 MiB more while the padding runs, a real out-of-memory in its middle."""
import json, os, runpy, sys, threading, time
sys.path.insert(0, os.getcwd())
import core.inference.diffusion_rocm_weight_pitch as W
_pad = W.pad_weights


def pad(*a, **k):
    import torch
    c = torch.cuda; oom = os.environ.get("R18Y_OOM") == "1"; total = c.mem_get_info(0)[1]; b0, r0, x0, s0 = c.memory_allocated(), c.memory_reserved(), c.max_memory_reserved(), W.STATS["bytes"]
    peak0 = c.max_memory_allocated(); c.reset_peak_memory_stats()
    if oom: c.empty_cache(); c.set_per_process_memory_fraction(min(1.0, (c.memory_reserved() + (100 << 20)) / c.get_device_properties(0).total_memory))
    t = time.time()
    try: n = _pad(*a, **k); c.synchronize()
    finally:
        if oom: c.set_per_process_memory_fraction(1.0)
    m = lambda v: round(v / 2**20)
    print("R18Y_PAD", json.dumps({"n": n, "s": round(time.time() - t, 3), "extra_mib": m(W.STATS["bytes"] - s0), "alloc": [m(b0), m(c.memory_allocated())], "reserved": [m(r0), m(c.memory_reserved())],
          "peak_during": [m(c.max_memory_allocated()), m(c.max_memory_reserved())], "peak_before": [m(peak0), m(x0)], "free_mib": m(c.mem_get_info(0)[0]), "ooms": W.STATS["oom"]}), flush = True)
    return n


def peaks():
    import torch
    last = None
    while True:
        time.sleep(0.25)
        try: v = [round(f() / 2**20) for f in (torch.cuda.memory_allocated, torch.cuda.memory_reserved, torch.cuda.max_memory_allocated, torch.cuda.max_memory_reserved)] if torch.cuda.is_initialized() else None
        except Exception: continue
        if v and v != last: print("R18Y_PEAK", *v, flush = True); last = v


W.pad_weights = pad
threading.Thread(target = peaks, daemon = True).start()
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name = "__main__")
