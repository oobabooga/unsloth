"""rows_arm.py ARM(real|ours) OUT : 4-bit linear by rows; ours = the one pass kernel over its tile choices, and dequantize + matmul."""
import json, os, sys, time, traceback
arm, out = sys.argv[1:3]
os.environ["UNSLOTH_BNB_SHIM"] = "0" if arm == "real" else "1"; os.environ["UNSLOTH_NF4_ROWS_HIP"] = "all"
import unsloth, torch, bitsandbytes as bnb
R = dict(arm = arm, bnb = bnb.__version__, shim = bool(getattr(bnb, "__unsloth_shim__", False)), gpu = torch.cuda.get_device_properties(0).gcnArchName, torch = torch.__version__, cells = []); assert R["shim"] == (arm != "real")
save = lambda: json.dump(R, open(out, "w"), indent = 1); sync = torch.cuda.synchronize
def tm(f, n = 30):
    for _ in range(3): f()
    T = []
    for _ in range(n):
        sync(); t = time.perf_counter()
        for _ in range(8): f()
        sync(); T.append((time.perf_counter() - t) / 8)
    return round(1e6 * sorted(T)[n // 2], 2)
if arm == "ours":
    from unsloth.kernels import nf4_rows_hip as H
    try:
        t = time.perf_counter(); H._kernel(0, True, (1, 4, 8)); R["first_build_s"] = time.perf_counter() - t; H._KERNELS.clear(); t = time.perf_counter(); H._kernel(0, True, (1, 4, 8)); R["second_build_s"] = time.perf_counter() - t; R["libs"] = {k: str(v._name) for k, v in H._LIBS.items()}
    except Exception: R["build_error"] = traceback.format_exc()[-3000:]; save(); print("BUILD FAILED"); sys.exit(1)
SHAPES = [(1024, 2560), (4096, 2560), (2560, 4096), (9728, 2560), (2560, 9728), (3072, 1024), (896, 1536), (32, 64)]
CONFIGS = [(1, 2, 4), (1, 2, 8), (1, 4, 1), (1, 4, 2), (1, 4, 4), (1, 4, 8), (2, 2, 4), (2, 2, 8), (2, 4, 4), (3, 2, 8), (4, 1, 8), (4, 2, 4)]
for dt in (torch.bfloat16, torch.float16):
    for N, K in SHAPES if dt is torch.bfloat16 else SHAPES[:2]:
        for nested in (True, False) if (N, K) in ((3072, 1024), (32, 64)) else (True,):
            g = torch.Generator().manual_seed(N * 7 + K); w = (torch.randn(N, K, generator = g) * 0.02).to(dt)
            l = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dt, quant_type = "nf4", compress_statistics = nested); l.weight = bnb.nn.Params4bit(w, requires_grad = False, quant_type = "nf4", compress_statistics = nested, module = l).cuda(); qs = l.weight.quant_state
            import copy; q32 = copy.copy(qs); q32.dtype = torch.float32; d32 = bnb.functional.dequantize_4bit(l.weight.data, q32).double(); d16 = bnb.functional.dequantize_4bit(l.weight.data, qs)
            c = dict(N = N, K = K, dt = str(dt), nested = nested, rows = {}); R["cells"].append(c)
            for M in (1, 2, 4, 8, 13, 16, 32, 64, 100, 128, 256, 384, 512):
                x = torch.randn(M, K, generator = g).to(dt).cuda(); ref = x.double() @ d32.t(); e = lambda y: float((y.double() - ref).norm() / ref.norm()); r = c["rows"][M] = {}
                with torch.no_grad():
                    if arm == "real": r["package"] = [tm(lambda: bnb.matmul_4bit(x, l.weight.data.t() if l.weight.data.shape[0] != 1 else l.weight.data, quant_state = qs)), e(l(x))]
                    else:
                        r["dequant"] = [tm(lambda: torch.nn.functional.linear(x, bnb.functional.dequantize_4bit(l.weight.data, qs))), e(torch.nn.functional.linear(x, d16))]
                        s2 = qs.state2 if nested else None; a = (x, l.weight.data, qs.absmax, s2.code if nested else None, s2.absmax if nested else None, qs.offset if nested else None, qs.code, N); r["max_ulp"] = 0
                        for cf in CONFIGS:
                            if K // 64 < cf[2]: continue
                            H._FORCED = cf
                            try:
                                y = H.nf4_rows(*a); r[str(cf)] = [tm(lambda: H.nf4_rows(*a)), e(y)]
                                if cf == CONFIGS[5]:
                                    b = torch.randn(N, generator = torch.Generator().manual_seed(1)).to(dt).cuda(); yb = H.nf4_rows(*a, bias = b); rb = ref + b.double(); r["bias_err"] = float((yb.double() - rb).norm() / rb.norm()); r["repeat"] = bool(torch.equal(H.nf4_rows(*a), y))
                            except Exception as err: r[str(cf)] = [None, str(err)[:200]]
                        H._FORCED = None
            save()
save(); print("OK")
