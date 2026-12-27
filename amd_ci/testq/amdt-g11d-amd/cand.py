"""tiles against the general rule at given sizes and rows. env TYPE FWD ROWS TILES CASES"""
import os, sys, statistics as st, time
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1"); os.environ.update(PROCS = "0", MORE = "1"); ONLY = os.environ.pop("ONLY", ""); os.environ["ONLY"] = "none"; sys.argv = [sys.argv[0], "/dev/null"]
import torch
_R = os.environ.pop("ROWS"); exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rsweep.py")).read().split("def all_kernels")[0])
from unsloth_zoo import rocm_expert_tiles as RT; RT._CARD[0] = False
S = {"gemma_up": (128, 1408, 2816), "gemma_down": (128, 2816, 704), "qwen4_up": (256, 1024, 2048), "qwen4_down": (256, 2048, 512), "q38_up": (128, 1280, 2560), "q38_down": (128, 2560, 640), "nc_up": (128, 768, 4096), "nc_down": (128, 4096, 768)}
f = ("gguf", getattr(T, os.environ["TYPE"])); fwd = os.environ["FWD"] == "1"; TS = [tuple(map(int, t.split("_"))) for t in os.environ["TILES"].split(",")]
def once(fn, k):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
for case, (E_, N, K) in S.items():
    if K % GGML_BLOCK[f[1]][0]: continue
    globals()["E"] = E_; sh = (N, K); p = stack(f, sh)
    for per in map(int, _R.split(",")):
        c = counts_of(per).to(D); M = int(c.sum()); x = torch.randn(M, K if fwd else N, device = D).to(bf); A = {"now": lambda: launch(f, x, p, sh, c, fwd, None), **{t: (lambda t = t: launch(f, x, p, sh, c, fwd, t)) for t in TS}}; R = {k: [] for k in A}
        for k in A: A[k]()
        n = max(3, min(40, int(12 / once(A["now"], 2))))
        for r in range(4):
            for k in (list(A) if r % 2 else list(A)[::-1]): A[k](); R[k].append(once(A[k], n))
        m = {k: st.median(v) for k, v in R.items()}; print("CA", os.environ["TYPE"], "fwd" if fwd else "bwd", case, per, "now", round(m["now"], 3), {"_".join(map(str, k)): round(v / m["now"], 2) for k, v in m.items() if k != "now"}, flush = True)
    del p
