"""The real fast_upload of a mapped safetensors file onto the card, reading through the mapping (0) or the file (1). uploadbench.py BACKEND FILE [GiB]"""
import hashlib, json, os, subprocess as sp, sys, time
def arm(backend, path, how):
    sys.path.insert(0, backend); import logging, torch; from safetensors import safe_open; from core.inference import diffusion_fast_load as fl
    class L:
        def __getattr__(self, n): return lambda f, *a, **k: print("LOG", f % a if a else f, flush=True)
    torch.zeros(1).cuda(); m = torch.nn.Module(); t = time.perf_counter()
    if how == "slices":
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys(): m.register_buffer(k, f.get_slice(k)[...])
    else:
        from safetensors.torch import load_file
        for k, v in load_file(path).items(): m.register_buffer(k, v)
    row = {"arm": os.environ.get("UNSLOTH_DIFFUSION_MAPPED_FILE_READ", "1"), "how": how, "open_s": round(time.perf_counter() - t, 3)}; t0 = t = time.perf_counter()
    with fl.fast_upload([m], "cuda", logger=L()): row["stage_s"] = round(time.perf_counter() - t, 3); t = time.perf_counter(); m.to("cuda")
    row["after_s"] = round(time.perf_counter() - t, 3); row["sum_s"] = round(time.perf_counter() - t0, 3)
    h = [int(b.view(torch.int64).sum()) for b in m.buffers()]; row["sha"] = hashlib.sha256(repr(h).encode()).hexdigest()[:12]; print("ROW " + json.dumps(row), flush=True); os._exit(0)
if __name__ == "__main__":
    if sys.argv[1] == "arm": arm(*sys.argv[2:])
    backend, path = sys.argv[1:3]; g = float(sys.argv[3]) if len(sys.argv) > 3 else 6
    import torch; from safetensors.torch import save_file
    save_file({f"b{i:03d}": torch.randint(-2**62, 2**62, (4 << 20,), dtype=torch.int64) for i in range(int(g * 32))}, path)
    with open(path, "rb", buffering=0) as h:
        while h.read(1 << 24): pass
    for how in ("slices", "file"):
        for a in "0 1 1 0 0 1 1 0".split(): sp.run([sys.executable, "-u", os.path.abspath(__file__), "arm", backend, path, how], env=dict(os.environ, UNSLOTH_DIFFUSION_MAPPED_FILE_READ=a), timeout=300)
    os.remove(path); print("=== DONE", flush=True)
