# Do the INT8 attention kernels of other Radeon chips build with the Triton of this system? Builds for another chip, runs nothing on it. usage: cross_build.py <studio/backend>
# The chip number is read out of every binary built: Triton keeps its target per kernel object, so switching the target alone rebuilds nothing. A chip that does not exist must fail.
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
from triton.runtime import driver, jit
from core.inference import diffusion_int8_attention as I
from core.inference import diffusion_int8_attention_triton as T
real = driver.active.get_current_target()
print("host", sys.platform, torch.__version__, real)
def kernels():
    return [k for f in jit._triton_jit_function_registry.values() for c in f.device_caches.values() for k in c[0].values()]
def chips():
    # the chip Triton was asked for, and the chip number inside the ELF binary (e_flags, low byte)
    return {(k.metadata.target.arch, hex(bytes(k.kernel)[0x30])) for k in kernels()}
numbers = {}
bad = 0
for arch in ("gfx1151", "gfx1100", "gfx1200", "gfx1201", "gfx1999"):
    target = type(real)(real.backend, arch, real.warp_size)
    driver.active.get_current_target = lambda t = target: t
    for f in jit._triton_jit_function_registry.values(): f.device_caches.clear()
    I._gfx_arch = lambda index, a = arch: a
    fail = []
    for name, heads in (("klein", 24), ("z-image", 30), ("qwen-2.1", 32), ("krea-2", 48)):
        for tokens in (4096, 1024):
            t0 = time.perf_counter(); n = len(kernels())
            try:
                config = I.select_config(I.device_config(0, 128, "triton"), 0)
                x = torch.empty((1, tokens, heads, 128), device = "cuda:0", dtype = torch.bfloat16)
                T.BUILD.on, T.BUILD.seen = True, {}
                I._run(x, x, x, "triton", config = config)
                print(arch, name, tokens, "asked for", len(T.BUILD.seen), "new", len(kernels()) - n, f"{time.perf_counter() - t0:.2f} s")
                if not T.BUILD.seen: fail.append("nothing asked for")
            except BaseException as exc:
                fail.append(repr(exc)[:200]); print(arch, name, tokens, "FAILED", repr(exc)[:200])
            finally:
                T.BUILD.on, T.BUILD.seen = False, None
    got = chips(); count = len(kernels()); right = count >= 3 and len(got) == 1 and next(iter(got))[0] == arch and not fail
    if right: right = next(iter(got))[1] not in numbers.values(); numbers[arch] = next(iter(got))[1]
    ok = (not right) if arch == "gfx1999" else right
    print("CHIP", arch, "binaries", count, "built for", sorted(got), "faults", len(fail), "->", "ok" if ok else "WRONG", flush = True)
    bad += not ok
print("RESULT", "PASS" if not bad else f"FAIL {bad}")
sys.exit(bool(bad))
