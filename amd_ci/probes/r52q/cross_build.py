# Do the INT8 attention kernels of other Radeon chips build with the Triton of this system? Builds for another chip, runs nothing on it. usage: cross_build.py <studio/backend>
import sys, time
sys.path.insert(0, sys.argv[1])
import torch
from triton.runtime import driver
from core.inference import diffusion_int8_attention as I
from core.inference import diffusion_int8_attention_triton as T
real = driver.active.get_current_target()
print("host", sys.platform, torch.__version__, real)
bad = 0
for arch in ("gfx1151", "gfx1100", "gfx1200", "gfx1201"):
    target = type(real)(real.backend, arch, real.warp_size)
    driver.active.get_current_target = lambda t = target: t
    I._gfx_arch = lambda index, a = arch: a
    for name, heads in (("klein", 24), ("z-image", 30), ("qwen-2.1", 32), ("krea-2", 48)):
        config = I.select_config(I.device_config(0, 128, "triton"), 0)
        for tokens in (4096, 1024):
            x = torch.empty((1, tokens, heads, 128), device = "cuda:0", dtype = torch.bfloat16)
            T.BUILD.on, T.BUILD.seen = True, {}
            t0 = time.perf_counter()
            try:
                I._run(x, x, x, "triton", config = config)
                built = len(T.BUILD.seen)
                ok = built > 0
                print(arch, name, tokens, "built" if ok else "NOTHING BUILT (void)", built, f"{time.perf_counter() - t0:.2f} s")
            except Exception as exc:
                ok = False
                print(arch, name, tokens, "FAILED", repr(exc)[:300])
            finally:
                T.BUILD.on, T.BUILD.seen = False, None
            bad += not ok
print("RESULT", "PASS" if not bad else f"FAIL {bad}")
sys.exit(bool(bad))
