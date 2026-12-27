"""Radeon: today's tiles against the measured table through the real entry points, at sizes and rows the sweep did not see; the LoRA added after the product, inside the kernel (sum starts from it) and inside at the end. rcheck.py OUT.json"""
import json, os, sys, time, statistics as st
OUT = sys.argv[1]; sys.argv = sys.argv[:2]; os.environ.setdefault("UNSLOTH_IS_PRESENT", "1"); ONLY_ = os.environ.pop("ONLY", ""); os.environ["ONLY"] = "none"
import torch
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rsweep.py")).read().split("def all_kernels")[0])
from unsloth_zoo import rocm_expert_tiles as RT
from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
T0 = time.time(); FMTS = [("gguf", t) for t in SMALL + BIG] + [("mxfp4", None), ("nvfp4", None), ("mxfp8", None)]
if ONLY_: FMTS = [f for f in FMTS if name(f) in ONLY_.split(",")]
SHAPES = {"gemma_up": (128, 1408, 2816), "gemma_down": (128, 2816, 704), "qwen4_up": (256, 1024, 2048), "q38_up": (128, 1280, 2560), "q38_down": (128, 2560, 640), "nc_up": (128, 768, 4096), "nc_down": (128, 4096, 768), "oss_up": (32, 5760, 2880), "oss_down": (32, 2880, 2880)}
if os.environ.get("CASES"): SHAPES = {k: v for k, v in SHAPES.items() if k in os.environ["CASES"].split(",")}
PER = [int(r) for r in os.environ.get("ROWS", "2,4,12,24,48,96,160,384").split(",")]; dev = torch.device("cuda", 0); res = []; assert RT._card(0) if hasattr(RT, "_card") else RT.rocm_tiles_on(0), "the table is off"; print("CK CARD", torch.cuda.get_device_name(), torch.__version__, triton.__version__, flush = True)
real_kernel = tk.mm_kernel; BIAS = [None]
class Hook:
    def __getitem__(s, grid):
        k = real_kernel[grid]
        def go(*a, **c):
            if BIAS[0] is not None and c.get("HAS_BIAS") in (2, 3): c["HAS_BIAS"] = BIAS[0]
            return k(*a, **c)
        return go
tk.mm_kernel = Hook()
if hasattr(o, "_rocm_adds_after"): o._rocm_adds_after = lambda *a: False   # "inside" must mean inside, also with today's tiles
mx._ROCM_MXFP8_AFTER = False; mx._rocm_adds_after = lambda *a: False
def dense(f, p, sh):
    q = [t[:4] if torch.is_tensor(t) else t for t in p] if isinstance(p, tuple) else p[:4]
    if f[0] == "gguf": return o._dequantize_impl(q, f[1], (4, *sh), torch.float32).double()
    if f[0] == "mxfp4": return mxfp4_dequantize_torch(q[0], q[1], dtype = torch.float32, transpose = False).double()
    return (pe.nvfp4_experts_dequantize_torch(q[0], q[1], q[2], dtype = torch.float32) if f[0] == "nvfp4" else pe.mxfp8_experts_dequantize_torch(q[0], q[1], dtype = torch.float32)).double()
def once(fn, k):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
slow = []; spill = []
for f in FMTS:
    for si, (case, (E, N, K)) in enumerate(SHAPES.items()):
        if f[0] == "gguf" and K % GGML_BLOCK[f[1]][0]: continue
        globals()["E"] = E; sh = (N, K); p = stack(f, sh); W = dense(f, p, sh)
        for fwd in (True, False):
            for per in PER:
                c = counts_of(per, skew = (si + PER.index(per)) % 3 != 0).to(D); M = int(c.sum()); x = torch.randn(M, K if fwd else N, device = D).to(bf); ends = [0] + torch.cumsum(c, 0).tolist(); d = (torch.randn(M, 16, device = D) @ torch.randn(16, N if fwd else K, device = D) * 1e-3).to(bf)
                def go(on, add = None, bias = None):
                    RT._CARD[0] = "gguf" if on else False; BIAS[0] = bias
                    if add == "after": return launch(f, x, p, sh, c, fwd, None) + d
                    return launch(f, x, p, sh, c, fwd, None, d if add else None)
                tile = (RT._CARD.__setitem__(0, "gguf"), RT.rocm_expert_tile(0, f[0], M / E, fwd, name(f)))[1]; A = {"old": lambda: go(False), "new": lambda: go(True), "after": lambda: go(True, "after"), "inside": lambda: go(True, "in"), "inside2": lambda: go(True, "in", 2)}
                if f[0] != "gguf": del A["inside2"]
                if tile is None: A.pop("old")
                er = {}
                if per <= 24:
                    ref = torch.cat([x[ends[e]:ends[e + 1]].double() @ (W[e % 4].t() if fwd else W[e % 4]) for e in range(E)])
                    for k in ("old", "new"): er[k] = round(float((A[k]().double() - ref).norm() / ref.norm()) * 100, 4) if k in A else None
                    er["inside"] = round(float((A["inside"]().double() - ref - d.double()).norm() / ref.norm()) * 100, 4); del ref
                elif "old" in A: a, b = A["old"]().float(), A["new"]().float(); er["old_new"] = round(float((a - b).norm() / a.norm()) * 100, 4); del a, b
                R = {k: [] for k in A}; order = list(A)
                sc = {}
                for k in order: A[k](); sc[k] = scratch(); A[k]()
                if any(v for k, v in sc.items() if k != "old"): spill.append((name(f), case, "fwd" if fwd else "bwd", per, sc))
                n = max(2, min(40, int(12 / once(A["new"], 2))))
                for i in range(2):
                    for k in order + order[::-1]: R[k].append(once(A[k], n))
                m = {k: round(st.median(v), 4) for k, v in R.items()}; r = dict(type = name(f), case = case, dir = "fwd" if fwd else "bwd", rows = per, tile = tile, ms = m, err = er, scratch = sc); res.append(r); q = (m["new"] / m["old"]) if "old" in m else None
                if q and q > 1.03: slow.append((name(f), case, r["dir"], per, round(q, 2)))
                print("CK", name(f), case, r["dir"], per, "tile", tile, m, "new/old", q and round(q, 3), "err", er, "scratch", {k: v for k, v in sc.items() if v}, flush = True); del x, d
        json.dump(res, open(OUT, "w")); del p, W; torch.cuda.empty_cache()
    print("TYPE DONE", name(f), round(time.time() - T0), flush = True)
print("CK DONE", len(res), "NEW TILES WITH SCRATCH:", spill, "slower than today:", slow, "inside against after:", {t: round(st.median([r["ms"]["inside"] / r["ms"]["after"] for r in res if r["type"] == t]), 3) for t in {r["type"] for r in res}}, flush = True)
