# GEMM micro benchmark at the shapes of a Qwen3-0.6B / Gemma-3-1B LoRA step. GFLOPS per variant and thread count.
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def best(f, n=5, warm=2):
    for _ in range(warm): f()
    t = []
    for _ in range(n):
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return sorted(t)[len(t) // 2]
N = 1024
S = [("up", 1024, 3072), ("down", 3072, 1024), ("q", 1024, 2048), ("k", 1024, 1024), ("g_up", 1152, 6912), ("head", 1024, 151936), ("loraA", 1024, 16), ("loraB", 16, 3072)]
base = torch.get_num_threads(); logical = os.cpu_count(); phys = logical // 2 if logical > 1 else 1
try:
    import psutil; phys = psutil.cpu_count(logical=False) or phys
except ImportError: pass
ths = sorted({max(1, phys // 2), phys, min(logical, 2 * phys), base})
print("MB threads", base, "phys", phys, "logical", logical, torch.__config__.parallel_info()[:600].replace("\n", " ; "), flush=True)
C = torch.ops.mkldnn
for dt in (torch.float32, torch.bfloat16):
    for th in ths:
        torch.set_num_threads(th)
        a = torch.randn(3000, 3000, dtype=dt); pk = 2 * 3000**3 / best(lambda: a @ a, 2, 1) / 1e9 if dt == torch.float32 or th == phys else 0
        print(f"MB {dt} thr={th} square3000 {pk:.0f} GF", flush=True)
        for name, i, o in S:
            if name == "head" and th != phys: continue
            n = 256 if name == "head" else N
            w = torch.randn(o, i, dtype=dt); x = torch.randn(n, i, dtype=dt); g = torch.randn(n, o, dtype=dt); fl = 2 * n * i * o / 1e9
            r = {}
            try:
                r["fwd"] = fl / best(lambda: torch.nn.functional.linear(x, w)); r["bwd"] = fl / best(lambda: g @ w)
                wt = w.t().contiguous(); r["fwd_t"] = fl / best(lambda: x @ wt); r["bwd_t"] = fl / best(lambda: g @ wt.t())
                try:
                    m = C._reorder_linear_weight(w, n); mt = C._reorder_linear_weight(wt, n)
                    r["fwd_pack"] = fl / best(lambda: C._linear_pointwise(x, m, None, "none", [], "")); r["bwd_pack"] = fl / best(lambda: C._linear_pointwise(g, mt, None, "none", [], ""))
                    r["fwd_dnn"] = fl / best(lambda: C._linear_pointwise(x, w, None, "none", [], ""))
                    r["bwd_dnn"] = fl / best(lambda: C._linear_pointwise(g, wt, None, "none", [], ""))
                except Exception as e: r["err"] = 0; print("pack err", str(e)[:200])
                if name in ("up", "head") and dt == torch.float32:
                    gw = best(lambda: g.t() @ x); r["wgrad"] = fl / gw
            except Exception as e: print("err", name, str(e)[:200])
            print(f"MB {str(dt)[6:]} thr={th} {name} {n}x{i}->{o} " + " ".join(f"{k}={v:.0f}" for k, v in r.items()), flush=True)
