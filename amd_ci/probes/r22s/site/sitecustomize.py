"""Loaded by Studio's server and by its encoder worker (PYTHONPATH). R22S_POOL: totals read like the smaller PC's (free memory is always the real one, read from the kernel).
Writes the allocator's use every second, every denoiser forward and the raw frames to R22S_DIR."""
import json, os, sys, threading, time
D, POOL, RAM = os.environ.get("R22S_DIR"), int(os.environ.get("R22S_POOL") or 0), int(os.environ.get("R22S_RAM") or 0); MIB = 1 << 20; HIDE, CAP = int(os.environ.get("R22S_HIDE") or 0), int(os.environ.get("R22S_CAP") or 0)
def put(**k):
    with open(D + "/mem.jsonl", "a", encoding = "utf-8") as f: f.write(json.dumps({"t": round(time.time(), 2), "pid": os.getpid(), "role": ROLE, **k}) + "\n")
def clip():
    try: return open(D + "/clip.txt").read().strip()
    except OSError: return "none"
def digest(x):
    import hashlib, torch
    return hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
def small():
    from pathlib import Path
    torch = None
    while torch is None or not hasattr(torch, "compile") or not hasattr(getattr(torch, "cuda", None), "mem_get_info"): time.sleep(0.01); torch = sys.modules.get("torch")
    c = torch.cuda; real = c.mem_get_info; S = next(iter(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total"))).parent
    def mem_get_info(device = None):
        f, t = real(device) if device is not None else real()
        left = int((S / "mem_info_gtt_total").read_text()) - int((S / "mem_info_gtt_used").read_text()) - HIDE * MIB
        return max(0, min(f, left, POOL * MIB)), min(t, POOL * MIB)
    c.mem_get_info = mem_get_info
    if hasattr(c, "memory"): c.memory.mem_get_info = mem_get_info
    props = c.get_device_properties
    class Props:   # the VAE decode picks its tiles by the total
        def __init__(self, r): self.__dict__["r"] = r
        def __getattr__(self, n): return min(self.r.total_memory, POOL * MIB) if n == "total_memory" else getattr(self.r, n)
    c.get_device_properties = lambda *a, **k: Props(props(*a, **k))
    put(kind = "small_pc", pool = POOL)
def meter():
    torch = None
    while torch is None or not hasattr(getattr(torch, "cuda", None), "memory_reserved"): time.sleep(0.1); torch = sys.modules.get("torch")
    c = torch.cuda; capped = not CAP or ROLE != "server"
    while True:
        if not capped and c.is_initialized():   # the part of the pool that only reads smaller: torch may not use more
            whole = c.get_device_properties(0); whole = getattr(whole, "r", whole).total_memory; f0 = c.set_per_process_memory_fraction; f0(CAP * MIB / whole)
            c.set_per_process_memory_fraction = lambda f, *a: f0(min(f, CAP * MIB / whole), *a); capped = True; put(kind = "capped", mib = CAP)
        a = r = 0; end = time.time() + 1; n = clip()
        while time.time() < end:
            try:
                if c.is_initialized(): a = max(a, c.memory_allocated()); r = max(r, c.memory_reserved())
            except Exception: pass
            time.sleep(0.02)
        if r: put(kind = "torch", clip = n, alloc = a // MIB, reserved = r // MIB)
def frames():
    m = None
    while m is None or not hasattr(m, "x264_frame"): time.sleep(0.1); m = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_encode")), None)
    old = m.x264_frame
    def x264_frame(av, rgb, **k):
        with open(f"{D}/{clip()}.rgb", "ab") as f: f.write(rgb.tobytes())
        return old(av, rgb, **k)
    m.x264_frame = x264_frame; put(kind = "frames_hooked")
def nohold():
    import contextlib
    m = None
    while m is None or not hasattr(m, "hold_builds"): time.sleep(0.05); m = next((v for k, v in list(sys.modules.items()) if k.endswith("diffusion_rocm_triton_conv3d")), None)
    m.hold_builds = lambda tight: contextlib.nullcontext(); put(kind = "nohold")
def denoiser():
    cls = None
    while cls is None: time.sleep(0.05); cls = getattr(sys.modules.get("diffusers.models.transformers.transformer_ltx2"), "LTX2VideoTransformer3DModel", None)
    import torch
    old = cls.__call__; seen = set()
    def weights(self):
        n = [0, 0, 0, 0]; at = {}
        for i, p in enumerate([*self.parameters(), *self.buffers()]):
            p = p.detach().as_subclass(torch.Tensor); at[p.device.type] = at.get(p.device.type, 0) + p.numel() * p.element_size()
            if p.device.type == "cuda" and p.numel(): n[i % 4] = (n[i % 4] * 31 + int(p.contiguous().view(-1).view(torch.uint8).sum(dtype = torch.int64))) % (1 << 61)
        return [hex(x)[2:] for x in n], {q: v >> 20 for q, v in at.items()}
    def call(self, *a, **k):
        first = clip() not in seen; seen.add(clip())
        if first:
            try: w, at = weights(self); put(kind = "weights", clip = clip(), sums = w, at_mib = at)
            except Exception as e: put(kind = "weights", clip = clip(), error = repr(e)[:300])
        torch.cuda.synchronize(); t = time.time(); q = {n: digest(k[n]) for n in ("hidden_states", "encoder_hidden_states", "audio_hidden_states") if isinstance(k.get(n), torch.Tensor)}
        try: r = old(self, *a, **k)
        except BaseException as e: put(kind = "forward", clip = clip(), error = repr(e)[:300]); raise
        torch.cuda.synchronize(); put(kind = "forward", clip = clip(), tokens = k["hidden_states"].shape[1], s = round(time.time() - t, 3), **q)
        if first:
            try:
                import numpy as np
                o = next(x for x in (r if isinstance(r, tuple) else r.to_tuple()) if isinstance(x, torch.Tensor)); np.save(f"{D}/first_{clip()}.npy", o.detach().float().cpu().numpy())
            except Exception as e: put(kind = "first_error", error = repr(e)[:200])
        return r
    cls.__call__ = call; put(kind = "denoiser_hooked")
if D:
    line = open("/proc/self/cmdline").read().split("\0") if os.path.exists("/proc/self/cmdline") else sys.argv; ROLE = "server" if any(x.endswith("run.py") for x in line) else "worker" if any("spawn_main" in x for x in line) else "other"
    if RAM:
        try:
            import psutil
            vm = psutil.virtual_memory; psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM * MIB)))(vm())
        except ImportError: pass
    for f in ([small] if POOL and ROLE != "other" else []) + ([meter] if ROLE != "other" else []) + ([frames, denoiser] + ([nohold] if os.environ.get("R22S_NOHOLD") else []) if ROLE == "server" else []): threading.Thread(target = f, daemon = True).start()
