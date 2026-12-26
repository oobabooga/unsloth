"""Studio's own server (run.py) on a machine that reads like a Ryzen AI PC with 32 GB of RAM: the GPU's pool is R22I_POOL MiB and torch may use only that, the RAM is
R22I_RAM MiB. R22I_POOL=0: the machine as it is. The free RAM is always the real one."""
import json, os, runpy, sys, time

OUT, POOL, RAM, DESK = os.environ["R22I_METER"], int(os.environ.get("R22I_POOL") or 0), int(os.environ.get("R22I_RAM") or 0), 500
MIB = 1 << 20


def small_ram():
    import psutil
    real = psutil.virtual_memory
    psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM * MIB)))(real())


def mapped():
    try:
        from core.inference import diffusion_stable_arena as A
        return int(A.mapped_bytes(0)), int(A.peak_mapped_bytes(0))
    except Exception: return 0, 0


def patch(D):
    import torch
    from core.inference import diffusion_memory as dm
    on = torch.cuda.is_available(); seen = {"kinds": []}
    if POOL:
        real, sysmem = dm._cuda_memory_reading, dm._system_memory_mib
        def reading(backend, *, ordinal = None):
            f, t, kind, basis = real(backend, ordinal = ordinal)
            used = (torch.cuda.memory_reserved() + mapped()[0]) // MIB if on else 0
            if kind not in seen["kinds"]: seen["kinds"].append(kind)
            return max(0, min(POOL - DESK - used, f if f is not None else POOL)), POOL, kind, basis
        dm._cuda_memory_reading = reading
        if on:  # the driver's own number, which the decode plans with
            raw = torch.cuda.mem_get_info
            def info(*a, **k): f, t = raw(*a, **k); return max(0, min(f, POOL * MIB)), POOL * MIB  # the holder's block is outside the small PC
            torch.cuda.mem_get_info = info
            from utils.hardware import hardware as hw
            whole, kernel = raw()[1], hw.rocm_linux_kernel_free_mib
            hw.rocm_linux_kernel_free_mib = lambda *a, **k: kernel(*a, **{**k, "total_bytes": whole})
        dm._system_memory_mib = lambda: (lambda v: (min(v[0] or RAM, RAM), v[1]))(sysmem())
        if on: torch.cuda.set_per_process_memory_fraction(min(1.0, (POOL - DESK) * MIB / torch.cuda.get_device_properties(0).total_memory), 0)
    # Studio may lower torch's limit itself; it can never raise it over the small PC's pool
    if on and POOL:
        real_set = torch.cuda.set_per_process_memory_fraction; top = min(1.0, (POOL - DESK) * MIB / torch.cuda.get_device_properties(0).total_memory); seen["limits"] = []
        def limited(f, *a): seen["limits"].append(round(f * 102400)); real_set(min(f, top), *a)
        torch.cuda.set_per_process_memory_fraction = limited
    latents = []
    def watch_decode(vae):
        if vae is None or getattr(vae, "_r22i", False): return
        vae._r22i = True; f0 = vae.decode
        def decode(z, *a, **k):
            import hashlib; latents.append(hashlib.sha256(z.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]); return f0(z, *a, **k)
        vae.decode = decode
    def big_maps():
        rows, cur = [], None
        for l in open("/proc/self/smaps"):
            if "-" in l.split(" ")[0] and ":" not in l.split(" ")[0]: cur = l.split()[-1] if len(l.split()) > 5 else "anon"; size = l.split()[0]
            elif l.startswith("Anonymous:") and int(l.split()[1]) > 200000: rows.append([int(l.split()[1]) >> 10, cur[-60:], size])
        return sorted(rows, reverse = True)[:10]
    real_gen = D.DiffusionBackend.generate
    def generate(self, *a, **k):
        row = {"error": None}; t0 = time.time(); latents.clear(); seen.get("limits", []).clear(); watch_decode(getattr(getattr(self._state, "pipe", None), "vae", None))
        if on: torch.cuda.reset_peak_memory_stats()
        try: return real_gen(self, *a, **k)
        except BaseException as e: row["error"] = f"{type(e).__name__}: {str(e)[:700]}"; raise
        finally:
            pipe = getattr(self._state, "pipe", None); where = {}
            for n in ("transformer", "text_encoder", "vae"):
                m = getattr(pipe, n, None)
                try: where[n] = sorted({f"{x.device.type}/{x.dtype}".replace("torch.", "") for x in m.parameters()})[:6]
                except Exception: pass
            try: row["anon_maps"] = big_maps()
            except Exception as e: row["anon_maps"] = repr(e)[:100]
            row.update(tile = str(getattr(getattr(pipe, "vae", None), "_unsloth_last_decode_tile", None)), latents = list(latents), limits = list(seen.get("limits", [])), reserved_now = torch.cuda.memory_reserved() // MIB if on else 0, alloc_now = torch.cuda.memory_allocated() // MIB if on else 0, s = round(time.time() - t0, 2), alloc_peak = torch.cuda.max_memory_allocated() // MIB if on else 0, reserved_peak = torch.cuda.max_memory_reserved() // MIB if on else 0, mapped_peak = mapped()[1] // MIB, kinds = list(seen["kinds"]), where = where, tiled = bool(getattr(getattr(pipe, "vae", None), "use_tiling", False)))
            with open(OUT, "a", encoding = "utf-8") as f: f.write(json.dumps(row) + "\n")
    D.DiffusionBackend.generate = generate
    print("r22i meter on, pool", POOL or "as it is", flush = True)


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
