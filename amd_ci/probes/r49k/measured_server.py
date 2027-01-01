"""Studio's own server (run.py) plus threads that write what PyTorch holds, which kernel each VAE convolution took (read only), and, when the file R49K_NUDGE appears, try to make the processor allocator give memory back."""
import hashlib, json, os, runpy, sys, threading, time
OUT = open(os.environ["R49K_TORCH"], "a", encoding = "utf-8", buffering = 1); CONV = open(os.environ["R49K_TORCH"].replace("torch_", "conv_"), "a", encoding = "utf-8", buffering = 1)
def watch():
    last = None
    while True:
        t = sys.modules.get("torch"); row = None
        try:
            if t is not None and t.cuda.is_initialized():
                row = [t.cuda.memory_allocated() >> 20, t.cuda.memory_reserved() >> 20]; h = getattr(t.cuda, "host_memory_stats", None)
                if h: s = h(); row += [s.get("allocated_bytes.current", 0) >> 20, s.get("reserved_bytes.current", 0) >> 20]
        except Exception as e: row = [repr(e)[:120]]
        if row is not None and row != last: OUT.write(json.dumps([round(time.time(), 2), *row]) + "\n"); last = row
        time.sleep(0.2)
def conv():
    """Count the routes, keep the lowest free memory seen, and hash what the decoder is given."""
    while True:
        m = next((v for k, v in list(sys.modules.items()) if k.endswith("diffusion_rocm_triton_conv3d") and hasattr(v, "_make_conv_forward")), None)
        if m is not None: break
        time.sleep(0.1)
    low = [1 << 60, 0]; seen = {}; free0, att0 = m._free_bytes, m._attempt
    def free(torch, device):
        f, t = free0(torch, device)
        if f < low[0]: low[:] = [f, t]
        return f, t
    def att(mod, input, weight, bias, key, gated, logger):
        y = att0(mod, input, weight, bias, key, gated, logger)
        try:
            if y[0] is None: k = f"{y[1]} {y[2]} {list(key[0])} {list(key[1])}"; seen[k] = seen.get(k, 0) + 1
            if int(key[1][1]) == 48: CONV.write(json.dumps([round(time.time(), 2), "latent", list(key[0]), hashlib.sha256(input.float().cpu().numpy().tobytes()).hexdigest()[:12]]) + "\n")
        except Exception as e: CONV.write(json.dumps([round(time.time(), 2), "error", repr(e)[:200]]) + "\n")
        return y
    m._free_bytes, m._attempt = free, att; CONV.write(json.dumps([round(time.time(), 2), "armed"]) + "\n"); last = None
    while True:
        c = dict(m.COUNTS)
        if c != last: CONV.write(json.dumps([round(time.time(), 2), "counts", c, low[0] >> 20, low[1] >> 20, dict(seen)]) + "\n"); last = c; low[:] = [1 << 60, low[1]]; seen.clear()
        time.sleep(0.5)
def nudge():
    f = os.environ.get("R49K_NUDGE") or ""
    while f and not os.path.exists(f): time.sleep(0.5)
    if not f: return
    import psutil, torch
    p = psutil.Process(); priv = lambda: getattr(p.memory_info(), "private", p.memory_info().rss) >> 20; r = {"start": priv(), "runs": []}
    for mib, n, gap in ((64, 12, 0), (64, 48, 0), (256, 12, 0), (64, 24, 0.02), (1024, 8, 0)):
        t = time.perf_counter(); s = []
        for _ in range(n): torch.empty(mib << 20, dtype = torch.uint8); time.sleep(gap) if gap else None; s.append(priv())
        r["runs"].append({"mib": mib, "n": n, "gap": gap, "seen": s, "s": round(time.perf_counter() - t, 3)}); time.sleep(1); r["runs"][-1]["after_1s"] = priv()
    open(f + ".done", "w").write(json.dumps(r))
for f in (watch, conv, nudge): threading.Thread(target = f, daemon = True).start()
if __name__ == "__main__": sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
