# h.py [small] : one grouped product after the other, torch's kernel against Unsloth's Triton kernel: ms (median and lowest, in turns) and the share of a small LoRA that arrives.
import json, os, sys, time; import unsloth, unsloth_zoo, torch; from unsloth_zoo.temporary_patches import moe_utils as mu, moe_grouped_fp16 as mg
small = "small" in sys.argv; dev = "cuda" if torch.cuda.is_available() else "cpu"; card = dev == "cuda"; BF = torch.bfloat16; REP = int(os.environ.get("REP", 9)); sync = torch.cuda.synchronize if card else (lambda: None)
print("CARD", torch.cuda.get_device_name() if card else "cpu", torch.cuda.get_device_capability() if card else "", torch.__version__, torch.version.cuda, "ours", mg.triton_grouped_available(torch.device("cuda", 0)) if card else None, "why not", mg.unavailable_reason() if hasattr(mg, "unavailable_reason") else "", flush = True)
g = torch.Generator(dev).manual_seed(0); rn = lambda *s: torch.randn(*s, generator = g, device = dev)
def alt(x, w, off):   # torch's kernel with a float32 result, if it has one
    return torch._grouped_mm(x, w, offs = off, out_dtype = torch.float32)
SH = {"Qwen3-30B gate_up": (128, 2048, 1536), "Qwen3-30B down": (128, 768, 2048), "Qwen4 gate_up": (256, 2048, 1024), "Gemma 4 26B gate_up": (128, 2816, 1408), "gpt-oss gate_up": (32, 2880, 5760), "Mixtral gate_up": (8, 4096, 28672)}
if small: SH = {"small": (8, 256, 128)}
ROWS = [int(v) for v in os.environ.get("ROWS", "16,32,64,256,1024,2048").split(",")]; R = 16
for name, (E, K, N) in SH.items():
    W = (rn(E, N, K) * K ** -0.5).to(BF); w = W.transpose(1, 2); wt = W; A = (rn(E, K, R) * K ** -0.5).to(BF); B = (rn(E, R, N) * R ** -0.5 * 1e-3).to(BF)
    for per in ROWS:
        M = per * E
        if M * N > 1.3e8 or (E < 64 and per > 1024): continue
        p = torch.softmax(torch.randn(E, generator = torch.Generator().manual_seed(1)) * .5, 0); e = torch.multinomial(p, M, replacement = True, generator = torch.Generator().manual_seed(2)).sort().values; off = torch.bincount(e, minlength = E).cumsum(0).to(torch.int32).to(dev); e = e.to(dev)
        x = rn(M, K).to(BF); gr = rn(M, N).to(BF); T = torch._grouped_mm(x, A, offs = off) if not card else mg.generic_grouped_mm(x, A, off); delta = lambda: torch._grouped_mm(T, B, offs = off)
        F = {"base torch": lambda: torch._grouped_mm(x, w, offs = off), "base ours": lambda: mg.generic_grouped_mm(x, w, off), "dX torch": lambda: torch._grouped_mm(gr, wt, offs = off), "dX ours": lambda: mg.generic_grouped_mm(gr, wt, off),
             "LoRA A torch": lambda: torch._grouped_mm(x, A, offs = off), "LoRA A ours": lambda: mg.generic_grouped_mm(x, A, off), "LoRA B torch": lambda: torch._grouped_mm(T, B, offs = off), "LoRA B ours": lambda: mg.generic_grouped_mm(T, B, off),
             "dA torch": lambda: mu._grouped_mm_fp16_wgrad_eager(x, T, off), "dA ours": lambda: mg.generic_grouped_wgrad(x, T, off, E), "dB torch": lambda: mu._grouped_mm_fp16_wgrad_eager(T, gr, off), "dB ours": lambda: mg.generic_grouped_wgrad(T, gr, off, E),
             # base + LoRA B: today's order, ours in one kernel, torch with one rounding in three ways
             "sum: torch, then + torch B": lambda: torch._grouped_mm(x, w, offs = off) + torch._grouped_mm(T, B, offs = off), "sum: torch, then + our B": lambda: torch._grouped_mm(x, w, offs = off) + mg.generic_grouped_mm(T, B, off), "sum: ours in one": lambda: mg.generic_grouped_mm_lora(x, w, off, T, B, 1.0),
             "sum: torch on [x|T] [W;B]": lambda: torch._grouped_mm(torch.cat((x, T), 1), torch.cat((W, B.transpose(1, 2)), 2).transpose(1, 2), offs = off), "sum: torch float32 + our B": lambda: alt(x, w, off).add_(mg.generic_grouped_mm(T, B, off)).to(BF)}
        res = {}; dead = {}
        for k in list(F):
            if not card and "our" in k: F.pop(k); continue
            try: o = F[k](); o = F[k](); del o
            except Exception as ex: dead[k] = f"{type(ex).__name__}: {ex}".splitlines()[0][:160]; F.pop(k)
        t = {k: [] for k in F}
        for r in range(REP):
            for k in (list(F) if r % 2 == 0 else list(F)[::-1]):
                f = F[k]; sync(); s = time.perf_counter(); o = f(); o2 = None; o = None; o = f(); o = None; sync(); t[k].append((time.perf_counter() - s) * 500)
        ex = torch.zeros(M, N, device = dev)
        lo = 0
        for i, hi in enumerate(off.tolist()):
            if hi > lo: torch.mm(T[lo:hi].float(), B[i].float(), out = ex[lo:hi])
            lo = hi
        share = {}
        for k in F:
            if k.startswith("sum"):
                keep = B.clone(); u = F[k]().float(); B.neg_(); v = F[k]().float(); B.copy_(keep); share[k] = round(float(((u - v) * ex).sum() / (2 * ex.square().sum())), 3); del u, v
        mem = {}
        if card:
            for k in F:
                if k.startswith("sum"): torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); a = torch.cuda.memory_allocated(); o = F[k](); o = None; mem[k] = (torch.cuda.max_memory_allocated() - a) >> 20
        print("H", json.dumps(dict(shape = name, E = E, K = K, N = N, per = per, rows = M, ms = {k: [round(sorted(v)[len(v) // 2], 3), round(min(v), 3), round(sorted(v[::2])[len(v[::2]) // 2], 3), round(sorted(v[1::2])[len(v[1::2]) // 2], 3)] for k, v in t.items()}, share = share, mib = mem, dead = dead)), flush = True)
    del W, w, wt, A, B
print("HDONE", flush = True); os._exit(0)
