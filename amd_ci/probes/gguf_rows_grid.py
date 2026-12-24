# compiled no-grad linear on packed GGUF blocks: main's route (unpack + multiply in the graph) against the fused kernel, by format, weight size and rows
import json, os, statistics as S, sys, time, torch
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")  # unsloth_zoo's import guard
from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.testing import random_packed
from unsloth_zoo.gguf_kernels.formats import GGMLType as T
if not torch.cuda.is_available(): sys.exit("NO_GPU")
dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
own = ops._traced_linear_ok; MODE = [None]; FAIL = []
EAGER = [0]  # calls that ran outside a compiled graph: every weight shares one code object, past the recompile limit Dynamo runs it eagerly
def route(x, *a):
    if not torch.compiler.is_compiling(): EAGER[0] += 1
    if torch.is_grad_enabled(): return own(x, *a)
    return MODE[0] == "unpack"
ops._traced_linear_ok = route
SH = [(2048, 1024), (4096, 1024), (6144, 1536), (8192, 2048), (9728, 2560), (12288, 4096), (19968, 6656), (6656, 19968)]
F = (os.environ.get("FORMATS") or "Q4_K,Q8_0,Q6_K,Q5_K,IQ2_XXS,IQ3_XXS,Q2_K,IQ4_XS,Q3_K").split(","); ROWS = [int(r) for r in (os.environ.get("ROWS") or "1,2,4,8,16,32,64,128").split(",")]; t00 = time.time(); R = {}
print("GRID", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.__version__, dt, "traced", ops._TRACED, "cap", ops._fused_max_rows(torch.device("cuda", 0), 12), flush=True)
for name in F:
    q = int(getattr(T, name))
    for n, k in SH:
        if time.time() - t00 > float(os.environ.get("LIMIT_S", "900")): print("GRID time limit", flush=True); break
        torch._dynamo.reset(); torch._dynamo.utils.counters.clear()
        p = random_packed(q, n, k, seed=1, special=False, device="cuda"); fn = {}
        for m in ("unpack", "fused"):
            MODE[0] = m
            def f(x, p=p, q=q, n=n, k=k): return ops.gguf_linear(x, p, q, (n, k))
            fn[m] = torch.compile(f, dynamic=True)
            with torch.no_grad():
                for r in (3, 5): fn[m](torch.zeros(r, k, device="cuda", dtype=dt))
        with torch.no_grad():
            MODE[0] = "unpack"; W32 = ops.gguf_linear(torch.eye(k, device="cuda", dtype=torch.float32), p, q, (n, k)).T.double()   # the weight, unpacked in fp32
        EAGER[0] = 0   # the fp32 weight above is read eagerly on purpose
        for r in ROWS:
            x = torch.randn(r, k, device="cuda", dtype=dt) * 0.1; tt = {m: [] for m in fn}; out = {}
            reps = 12 if n * k < 3e7 else 6
            with torch.no_grad():
                for rnd in range(7):
                    for m in (("unpack", "fused") if rnd % 2 else ("fused", "unpack")):
                        MODE[0] = m; torch.cuda.synchronize(); t = time.perf_counter()
                        for _ in range(reps): y = fn[m](x)
                        torch.cuda.synchronize(); tt[m].append((time.perf_counter() - t) / reps * 1e3); out[m] = y
            a, b = S.median(tt["unpack"][1:]), S.median(tt["fused"][1:]); d = ((out["fused"].float() - out["unpack"].float()).norm() / out["unpack"].float().norm()).item()
            ref = x.double() @ W32.T; e = {m: ((out[m].double() - ref).norm(dim=1) / ref.norm(dim=1)).max().item() for m in out}   # the worst single row
            BAD = "" if e["fused"] <= max(2 * e["unpack"], 0.02) else "  WRONG ROWS"
            if BAD: FAIL.append(f"{name} {n}x{k} rows {r}: wrong rows")
            R[f"{name}/{n}x{k}/{r}"] = [a, b, d, e['unpack'], e['fused']]; print(f"G {name} {n}x{k} rows {r}: unpack {a:.3f} fused {b:.3f} ms  {a / b:.2f}x  diff {d:.1e}  worst row vs fp32: unpack {e['unpack']:.1e} fused {e['fused']:.1e}{BAD}", flush=True)
        g = torch._dynamo.utils.counters['stats'].get('unique_graphs', 0); print(f"C {name} {n}x{k}: graphs {g} eager calls {EAGER[0]}", flush=True)
        if EAGER[0] or g < 2: FAIL.append(f"{name} {n}x{k}: graphs {g}, {EAGER[0]} calls not compiled")
        del p, fn, W32
        if len(sys.argv) > 1: json.dump(R, open(sys.argv[1], "w"))
print("GRID wrong rows or not compiled:", FAIL or "none", flush=True)
if FAIL or not R: sys.exit(1)
