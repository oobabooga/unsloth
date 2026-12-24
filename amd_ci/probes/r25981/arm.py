"""arm.py CHECKOUT MODE OUT: Studio's Triton start on this checkout, then one real kernel. MODE signed, unsigned or refused."""
import importlib.util, json, os, sys, time
from importlib.machinery import ExtensionFileLoader
root, mode, out = sys.argv[1:4]
sys.path[:0] = [root, os.path.join(root, "studio", "backend")]
real, seen = ExtensionFileLoader.create_module, []
def create_module(self, spec):
    if spec.name in ("cuda_utils", "hip_utils"):
        seen.append(spec.origin)
        if mode == "refused":
            raise ImportError(f"DLL load failed while importing {spec.name}: An Application Control policy has blocked this file.")
    return real(self, spec)
ExtensionFileLoader.create_module = create_module
obs = {"mode": mode}
try:
    obs["signed_wheel"] = importlib.util.find_spec("unsloth_triton_helper") is not None
    if mode != "signed":
        sys.modules["unsloth_triton_helper"] = None
    from utils.subprocess_compat import survive_refused_windows_libraries
    survive_refused_windows_libraries()
    import torch
    from core import _triton_guard as guard
    obs["guard_file"] = guard.__file__
    t = time.monotonic()
    obs["on"], obs["guard_s"] = guard.ensure_triton_builds(), round(time.monotonic() - t, 2)
    obs["reason"] = guard.triton_off_reason()
    if obs["on"]:
        import triton, triton.language as tl
        from triton.runtime import driver
        obs["triton"], obs["launch"] = triton.__version__, type(driver.active.utils.launch).__name__
        @triton.jit
        def k(a, b, o, s, n, B: tl.constexpr):
            i = tl.program_id(0) * B + tl.arange(0, B)
            m = i < n
            tl.store(o + i, tl.load(a + i, mask = m) * s + tl.load(b + i, mask = m), mask = m)
        n = 100003
        a, b = torch.randn(n, device = "cuda"), torch.randn(n, device = "cuda")
        o = torch.zeros_like(a)
        k[((n + 1023) // 1024,)](a, b, o, 0.5, n, 1024)
        obs["kernel_ok"] = torch.equal(o, a * 0.5 + b)
except BaseException as e:
    obs["error"] = f"{type(e).__name__}: {e}"[:500]
obs["library"] = ["signed" if "unsloth_triton_helper" in str(p) else "compiled here" for p in seen]
json.dump(obs, open(out, "w", encoding = "utf-8"))
sys.stdout.flush(); os._exit(0)
