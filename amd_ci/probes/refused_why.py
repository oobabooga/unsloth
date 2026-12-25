"""amdt_cell.py with a note of every attention call our kernel handed back: shape, dtype, mask, and who called. Same argv as amdt_cell.py."""
import atexit, collections, os, runpy, sys, traceback, unsloth
from unsloth.kernels import rocm_attention as ra
seen, inner = collections.Counter(), ra._tiled


def noted(Q, K, V, cu, mask, window, scale):
    out = inner(Q, K, V, cu, mask, window, scale)
    if out is None:
        calls = [f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in traceback.extract_stack() if "site-packages/torch/" not in f.filename and "decoder" not in f.name]
        seen[(tuple(Q.shape), str(Q.dtype), str(K.dtype), None if mask is None else tuple(mask.shape), None if cu is None else cu.tolist()[:6], " < ".join(calls[::-1][3:14]))] += 1
    return out


ra._tiled = noted
atexit.register(lambda: [print("REFUSED", n, k, flush = True) for k, n in seen.most_common(12)])
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "amdt_cell.py"), run_name = "__main__")
