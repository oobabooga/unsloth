"""python prof.py pkg|ours : where a 4-bit answer step spends its time on this card."""
import os, sys, time, cProfile, pstats, io, collections
arm = sys.argv[1]; os.environ["UNSLOTH_BNB_SHIM"] = "0" if arm == "pkg" else "1"; os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import unsloth, torch, bitsandbytes as bnb
from unsloth import FastLanguageModel
from unsloth.kernels import utils as U
sync = torch.cuda.synchronize; print("##", arm, bnb.__file__, torch.cuda.get_device_name(0), torch.__version__, flush = True)
assert bool(getattr(bnb, "__unsloth_shim__", False)) == (arm != "pkg")
def med(f, n = 7):
    t = sorted(f() for _ in range(n)); return t[n // 2]
def layer(N, K, M, call, n = 300):
    """host us per call (time to hand over), and us per call until the card is done"""
    def one():
        sync(); t = time.perf_counter()
        for _ in range(n): call()
        h = time.perf_counter() - t; sync(); return (h / n * 1e6, (time.perf_counter() - t) / n * 1e6)
    one(); r = sorted((one() for _ in range(5)), key = lambda x: x[1])[2]; return r
def setup(N, K, dtype = torch.bfloat16):
    torch.manual_seed(0); W = torch.randn(N, K).cuda() * .02
    m = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4", compress_statistics = True); m.weight = bnb.nn.Params4bit(W.cpu(), requires_grad = False, quant_type = "nf4", compress_statistics = True); return m.cuda()
with torch.inference_mode():
  for N, K in ((2048, 2048), (1024, 2048), (6144, 2048), (2048, 6144)):
    m = setup(N, K); q = m.weight.quant_state
    for M in (1, 2, 4, 8, 16):
        X = torch.randn(M, 1, K, dtype = torch.bfloat16, device = "cuda"); r = {}
        r["module"] = layer(N, K, M, lambda: m(X))
        r["fast_linear"] = layer(N, K, M, lambda: U.fast_linear_forward(m, X))
        r["matmul_4bit"] = layer(N, K, M, lambda: bnb.matmul_4bit(X, m.weight, quant_state = q))
        if arm != "pkg":
            from unsloth.kernels import nf4_rows_hip as H4, nf4_lora_rows_hip as L4
            x2 = X[:, 0]; r["nf4_linear"] = layer(N, K, M, lambda: H4.nf4_linear(x2, m.weight, q))
            A = torch.randn(16, K, dtype = X.dtype, device = "cuda") * 1e-3; B = torch.randn(N, 16, dtype = X.dtype, device = "cuda") * 1e-3
            r["with_lora"] = layer(N, K, M, lambda: L4.nf4_lora_linear(X, m.weight, q, A, B, 1.0))
            args = None; launch = H4.H.library("amdhip64").hipModuleLaunchKernel; keep = {}
            for cfg in ((1, 1, 8), (1, 2, 8), (1, 2, 4), (1, 4, 4), (1, 2, 16), (1, 4, 8), (2, 2, 8)):
                if (cfg[0] == 2) != (M > 8) or K // 64 < 2 * cfg[2]: continue
                H4._FORCED = cfg
                try:
                    def wrap(*a):
                        import ctypes  # own copies: the kernel's argument values die with the call that made them
                        own = [ctypes.c_void_p(ctypes.cast(a[9][i], ctypes.POINTER(ctypes.c_void_p))[0]) for i in range(9)] + [ctypes.c_int(ctypes.cast(a[9][i], ctypes.POINTER(ctypes.c_int))[0]) for i in range(9, 13)]
                        ptr = (ctypes.c_void_p * 13)(*(ctypes.addressof(o) for o in own)); keep["own"] = own; keep["a"] = (*a[:9], ptr, a[10]); return launch(*a)
                    wrap.argtypes = None
                    class Lib: hipModuleLaunchKernel = staticmethod(wrap)
                    real = H4.H.library; out = None
                    H4.H.library = lambda k: Lib if k == "amdhip64" else real(k); 
                    try: out = H4.nf4_linear(x2, m.weight, q)
                    finally: H4.H.library = real
                    a = list(keep["a"]); import ctypes
                    launch.argtypes = [ctypes.c_void_p, *([ctypes.c_uint] * 7), *([ctypes.c_void_p] * 3)]
                    r[f"raw{cfg}"] = layer(N, K, M, lambda: launch(*a))
                except Exception as e: r[f"raw{cfg}"] = repr(e)[:80]
                H4._FORCED = None
        print(f"{arm} {N}x{K} M={M}", {k: (round(v[0], 1), round(v[1], 1)) if isinstance(v, tuple) else v for k, v in r.items()}, flush = True)
m, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-1.7B", max_seq_length = 512, load_in_4bit = True); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
FastLanguageModel.for_inference(m)
P = [f"### Instruction:\nWrite a long story about {w}.\n\n### Response:\n" for w in ("a red fox", "the sea at night", "two brothers who repair a very old clock", "rain", "a small town", "winter", "the last train home", "a gardener")]
def gen(ids, n = 64):
    sync(); t = time.time(); m.generate(**ids, max_new_tokens = n, min_new_tokens = n, do_sample = False); sync(); return time.time() - t
for n in (1, 4, 8):
    ids = tok(P[:n], return_tensors = "pt", padding = True).to("cuda"); gen(ids); gen(ids); print(f"{arm} gen {n} prompts: {64 * n / med(lambda: gen(ids), 5):.1f} tok/s", flush = True)
    p = cProfile.Profile(); p.enable(); gen(ids); p.disable(); s = io.StringIO(); pstats.Stats(p, stream = s).sort_stats("tottime").print_stats(28); print("\n".join(l[:170] for l in s.getvalue().splitlines()[4:40]), flush = True)
    if n == 4:
        s = io.StringIO(); pstats.Stats(p, stream = s).sort_stats("cumtime").print_stats(45); print("\n".join(l[:170] for l in s.getvalue().splitlines()[6:55]), flush = True)
        with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as pr: gen(ids, 16)
        print(pr.key_averages().table(sort_by = "self_cuda_time_total" if False else "self_device_time_total", row_limit = 18, max_name_column_width = 60), flush = True)
