# pairs.py DIR : how much of the machine code kept under DIR still holds an unsafe pair
import glob, importlib.util, os, sys
import unsloth; from unsloth import _triton_dual_issue as D
n = bad = pairs = 0
for f in glob.glob(sys.argv[1] + "/**/*.amdgcn", recursive = True): t = open(f, errors = "replace").read(); k = sum(D.split_unsafe_pairs(t)[1:]); n += 1; bad += k > 0; pairs += k
ind = [f for f in glob.glob(sys.argv[1] + "/ind/**/*.amdgcn", recursive = True)]
from torch._inductor import async_compile as A
print("PAIRS", sys.argv[2], "kernels", n, "of them torch.compile's", len(ind), "with unsafe pairs", bad, "pairs", pairs, "| workers repaired here:", type(A._worker_compile_triton).__name__, flush = True); os._exit(0)
