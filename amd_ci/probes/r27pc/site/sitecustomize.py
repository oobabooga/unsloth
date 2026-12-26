"""Loaded by Studio's server and by its encoder worker (PYTHONPATH). R23V_POOL: totals read like the smaller PC's (free memory is always the real one, read from the kernel).
Writes the allocator's use every second, every denoiser forward and the raw frames to R23V_DIR."""
import json, os, sys, threading, time
D, POOL, RAM = os.environ.get("R23V_DIR"), int(os.environ.get("R23V_POOL") or 0), int(os.environ.get("R23V_RAM") or 0); MIB = 1 << 20; HIDE, CAP = int(os.environ.get("R23V_HIDE") or 0), int(os.environ.get("R23V_CAP") or 0)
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
    seen = None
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
        if r and n != seen: seen = n; put(kind = "setting", clip = n, value = os.environ.get("GPU_PINNED_MIN_XFER_SIZE"))
def frames():
    m = None
    while m is None or not hasattr(m, "x264_frame"): time.sleep(0.1); m = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_encode")), None)
    old = m.x264_frame; done = set()
    def x264_frame(av, rgb, **k):
        if clip() not in done: done.add(clip()); weights("after"); put(kind = "conv", clip = clip(), counts = next((dict(v.COUNTS) for k, v in list(sys.modules.items()) if k.endswith("core.inference.diffusion_rocm_triton_conv3d") and hasattr(v, "COUNTS")), None))
        with open(f"{D}/{clip()}.rgb", "ab") as f: f.write(rgb.tobytes())
        return old(av, rgb, **k)
    m.x264_frame = x264_frame; put(kind = "frames_hooked")
def pipe():
    for n, m in list(sys.modules.items()):
        if n.endswith("core.inference.video") and hasattr(m, "get_video_backend"): return m.get_video_backend()._state.pipe
def total(b):
    """Sum of a CPU byte tensor, in threads: torch needs 12 s for the 12 GB of a mapped GGUF (not aligned to 8 bytes), and that landed in the clip's time."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    a = b.numpy(); n = a.size // 8 * 8; step = 1 << 26
    with ThreadPoolExecutor(8) as ex: v = sum(ex.map(lambda i: int(np.add.reduce(np.frombuffer(a[i:min(i + step, n)], np.int64), dtype = np.int64)), range(0, n, step)))
    v = (v + int(a[n:].astype(np.int64).sum())) % (1 << 64); return v
def weights(at):
    """The bytes of every component's weights, wherever they lie: moving or streaming must not change them."""
    if os.environ.get("R23V_NOSUM"): return   # reading 12 GB before the first step also warms the file cache: clean times need a run without it
    import torch
    try:
        out, where, t = {}, {}, time.time()
        for name, m in sorted((getattr(pipe(), "components", None) or {}).items()):
            if not isinstance(m, torch.nn.Module): continue
            n = 0; where[name] = {}
            for p in [*m.parameters(), *m.buffers()]:
                p = p.detach().as_subclass(torch.Tensor) if hasattr(p, "as_subclass") else p
                if p.device.type == "meta" or not p.numel(): continue
                where[name][p.device.type] = where[name].get(p.device.type, 0) + p.numel() * p.element_size()
                b = p.contiguous().view(-1).view(torch.uint8); w = b[:b.numel() // 8 * 8]
                try: v = total(b) if b.device.type == "cpu" else (int(w.view(torch.int64).sum()) + int(b[w.numel():].sum(dtype = torch.int64))) % (1 << 64)
                except RuntimeError: v = int(b.sum(dtype = torch.int64))   # not aligned
                n = (n * 31 + v) % (1 << 61)
            out[name] = hex(n)[2:]
        put(kind = "weights", at = at, clip = clip(), sums = out, mib = {k: {d: q >> 20 for d, q in v.items()} for k, v in where.items()}, s = round(time.time() - t, 2))
    except Exception as e: put(kind = "weights", at = at, clip = clip(), error = repr(e)[:300])
def denoiser():
    import importlib
    for mod, name in (("ltx2", "LTX2VideoTransformer3DModel"), ("wan", "WanTransformer3DModel")): threading.Thread(target = hook, args = ("diffusers.models.transformers.transformer_" + mod, name), daemon = True).start()
def hook(mod, name):
    cls = None
    while cls is None: time.sleep(0.05); cls = getattr(sys.modules.get(mod), name, None)
    import torch
    old = cls.__call__; seen = set(); sync = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None
    def call(self, *a, **k):
        first = clip() not in seen; seen.add(clip())
        if first and clip() == os.environ.get("R23V_FAULT"):   # rehearsal: the check must see one changed byte
            q = next(iter(self.parameters())); q.data.view(-1).view(torch.uint8)[5] ^= 1
        if first: weights("before")
        sync(); t = time.time(); q = {n: digest(k[n]) for n in ("hidden_states", "encoder_hidden_states", "audio_hidden_states") if isinstance(k.get(n), torch.Tensor)}
        try: r = old(self, *a, **k)
        except BaseException as e: put(kind = "forward", clip = clip(), error = repr(e)[:300]); raise
        sync(); s = round(time.time() - t, 3); o = next((x for x in (r if isinstance(r, tuple) else r.to_tuple()) if isinstance(x, torch.Tensor)), None); put(kind = "forward", clip = clip(), tokens = k["hidden_states"].shape[1], s = s, out = None if o is None else digest(o), free = int(torch.cuda.mem_get_info()[0]) >> 20 if torch.cuda.is_available() else 0, **q)
        if first:
            try:
                import numpy as np
                o = next(x for x in (r if isinstance(r, tuple) else r.to_tuple()) if isinstance(x, torch.Tensor)); np.save(f"{D}/first_{clip()}.npy", o.detach().float().cpu().numpy())
            except Exception as e: put(kind = "first_error", error = repr(e)[:200])
        return r
    cls.__call__ = call; put(kind = "denoiser_hooked", cls = name)
def connectors():
    """The text connectors' own time per prompt, what they read from the disk, private memory before and after."""
    cls = None
    while cls is None: time.sleep(0.05); cls = next((getattr(m, "LTX2TextConnectors") for n, m in list(sys.modules.items()) if n.startswith("diffusers.") and n.endswith("connectors") and hasattr(m, "LTX2TextConnectors")), None)
    import torch
    old = cls.__call__; sync = lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None
    def facts():
        q = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/self/io")}["read_bytes"] >> 20; s = {l.split(":")[0]: l.split()[1] for l in open("/proc/self/status") if l.startswith(("RssAnon", "VmSwap"))}
        return q, (int(s["RssAnon"]) + int(s["VmSwap"])) >> 10
    def in_file(m):   # KiB of the weights on the CPU, and how many of them lie in a mapping of a model file (shared / private)
        import bisect
        L = sorted((int(a, 16), int(b, 16), l.split()[1][3]) for l in open("/proc/self/maps") if l.rstrip().endswith((".safetensors", ".gguf")) or "/blobs/" in l for a, b in [l.split()[0].split("-")]); out = {"cpu": 0, "s": 0, "p": 0}
        for p in {t.data_ptr(): t for t in [*m.parameters(), *m.buffers()] if t.device.type == "cpu"}.values():
            out["cpu"] += p.nbytes; i = bisect.bisect_right(L, (p.data_ptr(), 1 << 62, "")) - 1
            if i >= 0 and p.data_ptr() < L[i][1]: out[L[i][2]] += p.nbytes
        return {k: v >> 10 for k, v in out.items()}
    def call(self, *a, **k):
        held = in_file(self); sync(); r0, a0 = facts(); t = time.time(); where = sorted({p.device.type for p in self.parameters()})
        try: return old(self, *a, **k)
        finally: sync(); s = round(time.time() - t, 3); r1, a1 = facts(); put(kind = "connectors", clip = clip(), s = s, read_mib = r1 - r0, private_mib = a1 - a0, server_private_mib = a0, held_kib = held, weights_on = where, after_on = sorted({p.device.type for p in self.parameters()}))
    cls.__call__ = call; put(kind = "connectors_hooked")
def norefuse():
    """The change's size check for a clip off: what does a longer clip really need?"""
    m = None
    while m is None or not hasattr(m, "staged_clip_refusal"): time.sleep(0.02); m = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_ltx25")), None)
    m.staged_clip_refusal = lambda *a, **k: None; put(kind = "norefuse")
def resident():
    """Trial only (tree Q): blocks of the denoiser stay on the GPU while there is room, as on a graphics card."""
    m = None
    while m is None or not hasattr(m, "applies"): time.sleep(0.02); m = next((v for k, v in list(sys.modules.items()) if k.endswith("core.inference.video_stream_residency")), None)
    def applies(family_name, *, is_moe, offload_policy, device, modular = False, memory_mode = None): return not modular and not is_moe and str(family_name or "") in m.RESIDENT_FAMILIES and offload_policy in m.RESIDENT_POLICIES
    m.applies = applies; put(kind = "resident_trial")
def ring():
    """The buffer of the reader threads: its size, and whether its addresses are still mapped right after the encode and one second later."""
    m = None
    while m is None or not hasattr(m, "encoder_read_ahead"): time.sleep(0.05); m = next((v for k, v in list(sys.modules.items()) if k.endswith("diffusion_minimax_h3_image_te_read")), None)
    C = m.EncoderReadAhead; A, Z = C._allocate, C.close
    def mapped(lo, hi):   # MiB of the ring that lie in a mapping without a file
        n = 0
        for l in open("/proc/self/maps"):
            f = l.split(); a, b = (int(x, 16) for x in f[0].split("-"))
            if len(f) < 6 and a < hi and b > lo: n += min(b, hi) - max(a, lo)
        return n >> 20
    def private():
        s = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/self/status") if l.startswith(("RssAnon", "VmSwap", "VmLck", "VmPin"))}; return s
    def _allocate(self):
        A(self); q = self._slots; self._r27p = (q[0].data_ptr(), q[-1].data_ptr() + q[-1].numel()); put(kind = "ring", at = "made", clip = clip(), mib = mapped(*self._r27p), page_locked = bool(self.page_locked), pinned = bool(q[0].is_pinned()), private = private())
    def close(self):
        Z(self); at = self.__dict__.pop("_r27p", None)
        if at is None: return
        put(kind = "ring", at = "closed", clip = clip(), mib = mapped(*at), private = private())
        threading.Timer(1, lambda: put(kind = "ring", at = "closed + 1 s", clip = clip(), mib = mapped(*at), private = private())).start()
    C._allocate, C.close = _allocate, close; put(kind = "ring_hooked")
if D:
    line = open("/proc/self/cmdline").read().split("\0") if os.path.exists("/proc/self/cmdline") else sys.argv; ROLE = "server" if any(x.endswith("run.py") for x in line) else "worker" if any("spawn_main" in x for x in line) else "other"
    if RAM:
        try:
            import psutil
            vm = psutil.virtual_memory; psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM * MIB)))(vm())
        except ImportError: pass
    for f in ([small] if POOL and ROLE != "other" else []) + ([meter] if ROLE != "other" else []) + ([frames, denoiser, connectors] if ROLE == "server" else [ring] if ROLE == "worker" else []) + ([norefuse] if ROLE == "server" and os.environ.get("R22S_NOREFUSE") else []) + ([resident] if ROLE == "server" and os.environ.get("R23V_RESIDENT") else []): threading.Thread(target = f, daemon = True).start()
