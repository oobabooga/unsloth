"""pytest -p studioplug: what a picture load does first (ensure_triton_builds), and at the end the pairs in the machine code that ran."""
import atexit, json, os, sys
BACK = os.environ["STUDIO_BACKEND"]; sys.path.insert(0, BACK)
import torch
from core import _triton_guard as guard
ok = guard.ensure_triton_builds()
from triton.backends import backends
from torch._inductor import async_compile
print("GUARD builds", ok, "repaired", bool(getattr(backends["amd"].compiler.make_amdgcn, "_unsloth_dual_issue", False)), "torch.compile", type(async_compile._worker_compile_triton).__name__, "unsloth imported", "unsloth" in sys.modules, "zoo", "unsloth_zoo" in sys.modules, flush = True)
