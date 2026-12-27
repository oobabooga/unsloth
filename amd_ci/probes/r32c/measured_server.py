"""Studio's own server (run.py) on a machine that reads like a Ryzen AI PC with 32 GB of RAM: the GPU's pool is R32C_POOL MiB and torch may use only that, the RAM is
R32C_RAM MiB. R32C_POOL=0: the machine as it is. The free RAM is always the real one."""
import json, os, runpy, sys, time

OUT, POOL, RAM, DESK = os.environ["R32C_METER"], int(os.environ.get("R32C_POOL") or 0), int(os.environ.get("R32C_RAM") or 0), 500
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
        if vae is None or getattr(vae, "_r32c", False): return
        vae._r32c = True; f0 = vae.decode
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
    print("r32c meter on, pool", POOL or "as it is", flush = True)


def engine(B):
    """Switches of an arm: f = the engine's size-dependent FLUX schedule, a = no flash attention, t = whole-picture decode, p = everything on the processor."""
    sw = os.environ.get("R32C_SWITCH", "")
    if "f" in sw: B._request_scheduler = lambda state: "flux"; B._request_flow_shift = lambda state, w, h: None
    if "b" in sw or "c" in sw:  # 1536 px, 20 steps: b = time and guidance as the 16-bit programs round them, c = the same nudge the other way
        near = [1000, 984, 968, 948, 928, 904, 880, 856, 824, 796, 760, 720, 676, 628, 576, 512, 442, 358, 260, 143]; ts = [1 - i / 20 for i in range(20)]; e = 2.718281828459045 ** 1.15; exact = [e * t / (1 + (e - 1) * t) for t in ts]
        want = [n / 1000 if "b" in sw else min(1.0, 2 * x - n / 1000) for n, x in zip(near, exact)] + [0.0]; ask = B.build_img_gen_request
        def build(*a, **k):
            if k.get("width") == 1536 and k.get("steps") == 20: k.update(custom_sigmas = want, scheduler = None, flow_shift = None, distilled_guidance = 3.504 if "b" in sw else 3.496); print("r32c sampler: exact", [round(x, 4) for x in exact], "sent", [round(x, 4) for x in want], k["distilled_guidance"], flush = True)
            return ask(*a, **k)
        B.build_img_gen_request = build
    if not sw: return
    import subprocess; real = subprocess.Popen
    class Popen(real):
        def __init__(self, cmd, *a, **k):
            if isinstance(cmd, (list, tuple)) and "sd-" in os.path.basename(str(cmd[0])) and "--listen-port" in cmd:
                cmd = list(cmd)
                if "a" in sw and "--flash-attn" in cmd: cmd[cmd.index("--flash-attn") + 1] = "off"
                if "t" in sw and "--vae-tiling" in cmd:
                    cmd.remove("--vae-tiling")
                    if "--vae-tile-size" in cmd: i = cmd.index("--vae-tile-size"); del cmd[i:i + 2]
                if "h" in sw: cmd += [*([] if "--flash-attn" in cmd else ["--flash-attn", "off,diffusion=on,te=auto"]), *([] if "--vae-tiling" in cmd else ["--vae-tiling", "--vae-tile-size", "768"])]
                if "p" in sw: k["env"] = dict(k.get("env") or os.environ, GGML_VK_VISIBLE_DEVICES = "")
                if "m" in sw: k["env"] = dict(k.get("env") or os.environ, GGML_VK_DISABLE_COOPMAT = "1", GGML_VK_DISABLE_COOPMAT2 = "1")
                if "i" in sw: k["env"] = dict(k.get("env") or os.environ, GGML_VK_DISABLE_INTEGER_DOT_PRODUCT = "1")
                if "6" in sw: k["env"] = dict(k.get("env") or os.environ, GGML_VK_DISABLE_F16 = "1")
            super().__init__(cmd, *a, **k)
    subprocess.Popen = Popen
    print("r32c switches", sw, flush = True)


class Hook2:
    def find_spec(self, name, path = None, target = None):
        if name != "core.inference.sd_cpp_backend": return None
        sys.meta_path.remove(self); import importlib.util
        spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module): run(module); engine(module)
        spec.loader.exec_module = exec_module; return spec


class Hook3:
    """The PyTorch arm starts from the engine's noise: torch's own GPU generator over (channels, rows, columns)."""
    def find_spec(self, name, path = None, target = None):
        if name != "core.inference.diffusion_flux3" or os.environ.get("UNSLOTH_DIFFUSION_ENGINE") != "diffusers": return None
        sys.meta_path.remove(self); import importlib.util
        spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module):
            run(module)
            def noise(seed, height, width):
                import torch
                z = torch.randn((1, 128, height // 16, width // 16), generator = torch.Generator("cuda").manual_seed(int(seed)), device = "cuda"); print("r32c noise", seed, tuple(z.shape), [round(v, 4) for v in z.flatten()[:4].tolist()], flush = True)
                return z.to(torch.bfloat16).cpu()
            module.reference_noise = noise
        spec.loader.exec_module = exec_module; return spec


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
    sys.meta_path.insert(0, Hook()); sys.meta_path.insert(0, Hook2()); sys.meta_path.insert(0, Hook3()); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
