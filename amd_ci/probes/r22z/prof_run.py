"""prof_run.py run.py ARGS: Studio's server; when PROF_REQ appears, torch.profiler runs over two whole steps (counted by int8 GEMM launches) and the device kernels go to that file's .json."""
import json, os, runpy, sys, threading, time
REQ = os.environ["PROF_REQ"]; N = [0]; P = {"p": None, "at": None}; PER = int(os.environ.get("PROF_PER_STEP", "198"))
def tick():
    N[0] += 1
    if P["at"] is None and P["p"] is None and N[0] % PER == 1 and os.path.exists(REQ):
        import torch; os.remove(REQ); P["at"] = N[0]; torch.cuda.synchronize(); P["t"] = time.perf_counter()
        P["p"] = torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes = True); P["p"].start()
    elif P["p"] is not None and N[0] == P["at"] + 2 * PER:
        import torch; torch.cuda.synchronize(); wall = time.perf_counter() - P["t"]; p = P["p"]; p.stop(); P["p"] = P["at"] = None; f = REQ + f".{N[0]}.trace.json"
        try: p.export_chrome_trace(f); s = p.key_averages(group_by_input_shape = True).table(sort_by = "self_cuda_time_total", row_limit = 45, max_name_column_width = 60, max_shapes_column_width = 70)
        except Exception as e: s = repr(e)
        open(REQ + ".done", "w").write(json.dumps({"wall_s": wall, "trace": f, "table": s}))
def wrap(f):
    def g(*a, **k): tick(); return f(*a, **k)
    return g
def run():
    while True:
        m = sys.modules.get("core.inference.diffusion_native_w8a8_rdna")
        if m is not None and hasattr(m, "_mm_launch"): m._mm_launch = wrap(m._mm_launch); return
        time.sleep(0.002)
if __name__ == "__main__":
    threading.Thread(target = run, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path[0] = os.getcwd(); runpy.run_path(sys.argv[0], run_name = "__main__")
