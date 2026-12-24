"""count_run.py run.py ARGS: runs Studio's server and counts int8 kernel launches by name, and Dynamo's graphs, into COUNT_OUT every 0.4 s."""
import json, os, runpy, sys, threading, time
OUT = os.environ["COUNT_OUT"]; N = {}
P = {"diffusion_convrot_quant": ("_h16_launch", "_h16x_launch", "_rotq_launch"), "diffusion_int8_gemm": ("_launch_or_ref", "_launch", "_launch_tma"), "diffusion_flux3_step_kernels": ("_launch_native", "_launch_pre"),
     "diffusion_native_w8a8_rdna": ("_rotq_launch", "_mm_launch"), "diffusion_native_w8a8_cuda": ("_launch",), "diffusion_rdna_lora": ("_launch_down", "_launch_mm")}
def wrap(key, f):
    def g(*a, **k): N[key] = N.get(key, 0) + 1; return f(*a, **k)
    g.__dict__.update(getattr(f, "__dict__", {})); g.__wrapped__ = f; return g
def run():
    left = {(m, n) for m, ns in P.items() for n in ns}; last = 0
    while True:
        for m, n in list(left):
            mod = sys.modules.get("core.inference." + m)
            if mod is not None and hasattr(mod, n): setattr(mod, n, wrap(m.replace("diffusion_", "") + "." + n, getattr(mod, n))); left.discard((m, n))
        if time.time() - last > 0.4 and "torch" in sys.modules:
            last = time.time(); c = dict(N); u = sys.modules.get("torch._dynamo.utils")
            if u is not None and hasattr(u, "counters"): c["graphs"] = int(u.counters["stats"].get("unique_graphs", 0))
            f = sys.modules.get("core.inference.diffusion_flux_convrot_fused")
            if f is not None and hasattr(f, "call_counts"): c.update({"eager_" + k: v for k, v in f.call_counts().items() if v})
            try: open(OUT + ".t", "w").write(json.dumps(c)); os.replace(OUT + ".t", OUT)
            except OSError: pass
        time.sleep(0.002 if left else 0.1)
if __name__ == "__main__":
    threading.Thread(target = run, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path[0] = os.getcwd(); runpy.run_path(sys.argv[0], run_name = "__main__")
