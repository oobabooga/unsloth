"""Studio's own server (run.py) on a machine that reads like a Ryzen AI PC with X3R_RAM MiB of RAM under Windows: the driver reports X3R_POOL MiB for the GPU. What the driver
calls free moves as the real one does (it counts shared memory twice). X3R_POOL=0: the machine as it is. The free RAM is always the real one."""
import json, os, runpy, sys, time
OUT, POOL, RAM = os.environ["X3R_METER"], int(os.environ.get("X3R_POOL") or 0), int(os.environ.get("X3R_RAM") or 0); MIB = 1 << 20
def put(row):
    with open(OUT, "a", encoding = "utf-8") as f: f.write(json.dumps(row) + "\n")


def small_ram():
    import psutil
    real = psutil.virtual_memory; own = int(os.environ.get("X3R_OWN") or 0); left = own - 2385 if own else 0
    def mine():
        """GPU memory this process holds: on the PC meant here it is no RAM."""
        t = sys.modules.get("torch")
        try: return t.cuda.memory_reserved() if t is not None and t.cuda.is_initialized() else 0
        except Exception: return 0
    psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM * MIB), available = max(0, v.available - (max(0, left * MIB - mine()) if own else 0))))(real())


def patch(D):
    import torch
    from core.inference import diffusion_memory as dm
    on = torch.cuda.is_available()
    if POOL and on:
        real = torch.cuda.mem_get_info
        def info(*a, **k): f, t = real(*a, **k); return max(0, POOL * MIB - (t - f)), POOL * MIB
        torch.cuda.mem_get_info = info
        try:
            from utils.hardware import hardware as hw
            own = int(os.environ.get("X3R_OWN") or 0); held, shared = int(os.environ.get("X3R_HELD") or 0), int(os.environ["X3R_SHARED"]); rec, use = hw._windows_amd_adapter_records_by_luid, hw._rocm_windows_adapter_memory_bytes
            hw._windows_amd_adapter_records_by_luid = lambda *a, **k: {l: ({**v, "shared_memory_bytes": shared * MIB, **({"dedicated_memory_bytes": own * MIB} if own else {})} if v.get("shared_memory_bytes") else v) for l, v in (rec(*a, **k) or {}).items()}
            hw._rocm_windows_adapter_memory_bytes = lambda l: (lambda u: None if u is None else max(0, u - held * MIB))(use(l))
        except Exception as e: put({"check_error": "share " + repr(e)[:200]})
    text = dm._unified_memory_shortfall_text; seen = set()
    def shortfall(plan, family):
        m = text(plan, family)
        try:
            row = {"check": {"share": dm.windows_apu_share_mib() if hasattr(dm, "windows_apu_share_mib") else None, "as_card": dm.apu_pool_is_card() if hasattr(dm, "apu_pool_is_card") else None, "refused": m is not None, "family": family, "estimates": {k: v for k, v in plan.estimates.items() if isinstance(v, (int, float))}, "memory": str(plan.device_memory), "policy": getattr(plan, "offload_policy", None), "ram_available": dm._available_system_memory_mib()}}
            if str(row) not in seen: seen.add(str(row)); put(row)
        except Exception as e: put({"check_error": repr(e)[:200]})
        return m
    dm._unified_memory_shortfall_text = shortfall
    real_fits = dm.apu_pool_offload_fits
    def fits(plan, *a, **k):
        v = real_fits(plan, *a, **k)
        try: put({"check_error": f"fits {v} free_known {plan.device_memory.free_mib is not None} ram {dm._available_system_memory_mib()} server {dm._server_ram_mib()} commit {dm._windows_commit_headroom_mib()} weights {plan.estimates.get('model_dense_mib')}"})
        except Exception as e: put({"check_error": "fits " + repr(e)[:200]})
        return v
    dm.apu_pool_offload_fits = fits
    latents, seen_limits = [], []
    if on:
        real_set = torch.cuda.set_per_process_memory_fraction
        def limited(f, *a): seen_limits.append(round(f * torch.cuda.get_device_properties(0).total_memory / MIB)); real_set(f, *a)
        torch.cuda.set_per_process_memory_fraction = limited
    def watch_decode(vae):
        if vae is None or getattr(vae, "_x3r", False): return
        vae._x3r = True; f0 = vae.decode
        def decode(z, *a, **k):
            import hashlib; latents.append(hashlib.sha256(z.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]); return f0(z, *a, **k)
        vae.decode = decode
    real_gen = D.DiffusionBackend.generate
    def generate(self, *a, **k):
        row = {"error": None}; t0 = time.time(); latents.clear(); seen_limits.clear(); watch_decode(getattr(getattr(self._state, "pipe", None), "vae", None))
        if on: torch.cuda.reset_peak_memory_stats()
        try: return real_gen(self, *a, **k)
        except BaseException as e: row["error"] = f"{type(e).__name__}: {str(e)[:700]}"; raise
        finally:
            pipe = getattr(self._state, "pipe", None); where = {}
            for n in ("transformer", "text_encoder", "vae"):
                try: where[n] = sorted({f"{x.device.type}/{x.dtype}".replace("torch.", "") for x in getattr(pipe, n).parameters()})[:6]
                except Exception: pass
            if on: row.update(reserved_now = torch.cuda.memory_reserved() // MIB, alloc_now = torch.cuda.memory_allocated() // MIB, alloc_peak = torch.cuda.max_memory_allocated() // MIB, reserved_peak = torch.cuda.max_memory_reserved() // MIB)
            row.update(limits = list(seen_limits), tile = str(getattr(getattr(pipe, "vae", None), "_unsloth_last_decode_tile", None)), latents = list(latents), s = round(time.time() - t0, 2), where = where, tiled = bool(getattr(getattr(pipe, "vae", None), "use_tiling", False))); put(row)
    D.DiffusionBackend.generate = generate
    put({"check_error": f"driver cache {os.environ.get('GPU_RESOURCE_CACHE_SIZE')} {os.environ.get('UNSLOTH_GPU_RESOURCE_CACHE_DEFAULTED')}"})
    print("x3r meter on, pool", POOL or "as it is", flush = True)


class Hook:
    """Patches core.inference.diffusion right after its import."""
    def find_spec(self, name, path = None, target = None):
        if name != "core.inference.diffusion": return None
        sys.meta_path.remove(self); import importlib.util
        spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module): run(module); patch(module)
        spec.loader.exec_module = exec_module; return spec


if __name__ == "__main__":
    if RAM: small_ram()
    sys.meta_path.insert(0, Hook()); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
