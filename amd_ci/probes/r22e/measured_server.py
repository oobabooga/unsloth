"""Studio's own server (run.py) with a memory meter: torch's allocator peak of every part of a request (text encoder, VAE encode, denoiser, VAE decode).
R20V_CARD_GB=N: the shared-memory GPU is presented as a card with N GB of its own memory and torch's allocator is limited to it, 900 MiB less for a desktop."""
import json, os, runpy, sys, threading, time

OUT, CARD, HOLD = os.environ["R20V_METER"], float(os.environ.get("R20V_CARD_GB") or 0), 900
MIB = 1 << 20


class Meter:
    """Splits the allocator's peak by phase; Studio's own readers of the peak still see the peak since their own reset."""
    def __init__(self):
        import torch
        self.cuda = torch.cuda; self.on = torch.cuda.is_available(); self.carry = 0; self.stack = ["other"]; self.phases = {}; self.calls = {}; self.starts = {}; self.lock = threading.RLock()
        if self.on:
            self.max, self.reset = torch.cuda.max_memory_allocated, torch.cuda.reset_peak_memory_stats
            torch.cuda.max_memory_allocated = lambda *a, **k: max(self.max(*a, **k), self.carry)
            torch.cuda.reset_peak_memory_stats = self._user_reset
    def _user_reset(self, *a, **k):
        with self.lock: self._absorb(); self.carry = 0; self.reset(*a, **k)
    def _absorb(self):
        v = self.max() if self.on else 0; n = self.stack[-1]; self.carry = max(self.carry, v); self.phases[n] = max(self.phases.get(n, 0), v)
    def begin(self, n):
        with self.lock:
            self._absorb(); self.on and self.reset(); self.stack.append(n); self.calls[n] = self.calls.get(n, 0) + 1
            self.starts[n] = max(self.starts.get(n, 0), self.now())
    def end(self, n):
        with self.lock:
            self._absorb(); self.on and self.reset()
            if self.stack[-1] == n: self.stack.pop()
    def now(self): return self.cuda.memory_allocated() if self.on else 0
    def fresh(self):
        with self.lock: self.stack = ["other"]; self._absorb(); self.on and self.reset(); self.phases, self.calls, self.starts = {}, {}, {}
    def done(self):
        with self.lock: self._absorb(); return dict(self.phases), dict(self.calls), dict(self.starts)


def mapped():
    try:
        from core.inference import diffusion_stable_arena as A
        return int(A.mapped_bytes(0)), int(A.peak_mapped_bytes(0))
    except Exception: return 0, 0


def patch(D):
    import torch
    from core.inference import diffusion_memory as dm
    m = Meter()
    if CARD:
        real = dm._cuda_memory_reading; total = int(CARD * 1024)
        def reading(backend, *, ordinal = None):
            f, t, kind, basis = real(backend, ordinal = ordinal)
            used = (torch.cuda.memory_reserved() + mapped()[0]) // MIB if torch.cuda.is_available() else 0
            return max(0, min(total - HOLD - used, f if f is not None else total)), total, "discrete_vram", None
        dm._cuda_memory_reading = reading
        if m.on: torch.cuda.set_per_process_memory_fraction(min(1.0, (total - HOLD) * MIB / torch.cuda.get_device_properties(0).total_memory), 0)
    note = {}
    real_v = D.image_activation_verdict
    def verdict(**kw):
        v = real_v(**kw); note.update(action = str(getattr(v, "action", v)), condition_pixels = kw.get("condition_pixels"), persistent_mib = kw.get("persistent_mib"), fields = {k: str(x)[:300] for k, x in vars(v).items()} if hasattr(v, "__dict__") else str(v)[:900])
        return v
    D.image_activation_verdict = dm.image_activation_verdict = verdict
    ticks = []; latents = []
    def tick(mod, args, kw):
        if m.on: torch.cuda.synchronize()
        cache = kw.get("kv_cache"); entry = cache.get_layer(0) if cache is not None else None; k = getattr(entry, "k", None)
        ticks.append((round(time.time(), 3), m.now() // MIB, None if k is None else k.device.type, None if k is None else bool(k.is_pinned())))
    def wrap(pipe):
        for name, phase in (("transformer", "denoise"), ("text_encoder", "text")):
            mod = getattr(pipe, name, None)
            if mod is None or getattr(mod, "_r20v", False): continue
            mod._r20v = True
            if phase == "denoise": mod.register_forward_pre_hook(tick, with_kwargs = True)
            mod.register_forward_pre_hook(lambda *_, p = phase: m.begin(p)); mod.register_forward_hook(lambda *_, p = phase: m.end(p), always_call = True)
        vae = getattr(pipe, "vae", None)
        if vae is not None and not getattr(vae, "_r20v", False):
            vae._r20v = True
            for name in ("encode", "decode"):
                def timed(*a, _f = getattr(vae, name), _n = "vae_" + name, **k):
                    if _n == "vae_decode":
                        import hashlib; latents.append(hashlib.sha256(a[0].detach().float().cpu().numpy().tobytes()).hexdigest()[:16])
                    m.begin(_n)
                    try: return _f(*a, **k)
                    finally: m.end(_n)
                setattr(vae, name, timed)
    real_gen = D.DiffusionBackend.generate
    def generate(self, *a, **k):
        row = {"pictures": 0, "error": None}
        try: wrap(self._state.pipe); row["pictures"] = (1 if k.get("init_image") else 0) + len(k.get("reference_images") or [])
        except Exception as e: row["wrap_error"] = repr(e)[:300]
        note.clear(); ticks.clear(); latents.clear(); m.fresh(); m0, t0 = m.now(), time.time(); map0 = mapped()[0]
        try: return real_gen(self, *a, **k)
        except BaseException as e: row["error"] = f"{type(e).__name__}: {str(e)[:700]}"; raise
        finally:
            ph, calls, starts = m.done(); up = lambda v: round((v - m0) / MIB)
            row.update(ticks = list(ticks), latents = list(latents), tiled = bool(getattr(self._state.pipe.vae, 'use_tiling', False)) if self._state else None, rss_mib = int(open('/proc/self/statm').read().split()[1]) * 4096 // MIB, guidance = k.get("guidance"), steps = k.get("steps"), size = [k.get("width"), k.get("height")], s = round(time.time() - t0, 1), at_start_mib = round(m0 / MIB), mapped_mib = [round(map0 / MIB), round(mapped()[1] / MIB)],
                       reserved_mib = round(torch.cuda.max_memory_reserved() / MIB) if m.on else 0, peak_mib = {n: round(v / MIB) for n, v in ph.items()}, above_start_mib = {n: up(v) for n, v in ph.items()}, before_mib = {n: up(v) for n, v in starts.items()}, calls = calls, check = json.loads(json.dumps(note, default = str)))
            with open(OUT, "a", encoding = "utf-8") as f: f.write(json.dumps(row) + "\n")
    D.DiffusionBackend.generate = generate
    print("r20v meter on, card", CARD or "as it is", flush = True)


class Hook:
    """Patches core.inference.diffusion right after its import."""
    def find_spec(self, name, path = None, target = None):
        if name != "core.inference.diffusion": return None
        sys.meta_path.remove(self); import importlib.util
        spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module): run(module); patch(module)
        spec.loader.exec_module = exec_module; return spec


if __name__ == "__main__":
    sys.meta_path.insert(0, Hook()); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
