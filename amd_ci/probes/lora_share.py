"""How much of a small LoRA is left after a layer's bf16 rounding (1.0 = all of it) on this card, by BLAS library, for training calls and one-token decoding. argv: OUT"""
import json, sys, types, unsloth, torch
from unsloth.kernels import utils as U, fast_lora as FL
CPU = not torch.cuda.is_available(); dev = "cpu" if CPU else "cuda"; D = torch.bfloat16; res = {"ok": True, "failed": [], "hip": torch.version.hip, "train": {}, "decode": {}}
bnb = None if CPU else __import__("bitsandbytes"); HIP = torch.version.hip is not None; LIBS = ["cpu"] if CPU else ["rocblas", "hipblaslt"] if HIP else ["cublas"]
share = lambda change, exact: ((change.double() * exact).sum() / (exact * exact).sum()).item()


def weight(N, K, four):
    W = torch.randn(N, K, generator = torch.Generator().manual_seed(N + K)) * 0.02
    if not four: W = W.to(dev, D); return W, None, W.double()
    l = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = D, quant_type = "nf4", compress_statistics = True); l.weight = bnb.nn.Params4bit(W.to(D), requires_grad = False, quant_type = "nf4", compress_statistics = True); l = l.cuda()
    return l.weight, l.weight.quant_state, None


def lora(N, K, R, rel):
    g = torch.Generator().manual_seed(R); A, B = torch.randn(R, K, generator = g), torch.randn(N, R, generator = g)
    s = rel * 0.02 / (R ** 0.5); return A.to(dev, torch.float32).requires_grad_(), (B * s).to(dev, torch.float32).requires_grad_()


for lib in LIBS:
    if HIP: torch.backends.cuda.preferred_blas_library({"rocblas": "cublas", "hipblaslt": "cublaslt"}[lib])
    for N, K in ((1024, 1024), (3072, 1024), (1024, 3072), (2048, 2048), (8192, 2048), (2048, 8192)):
        for four in ((False,) if CPU else (False, True)):
            W, st, _ = weight(N, K, four)
            for rel in (1e-2, 1e-3, 2e-4):
                A, B = lora(N, K, 16, rel); row = {}
                for T in ((300,) if CPU else (300, 2048)):
                    X = torch.randn(1, T, K, device = dev, dtype = D, generator = torch.Generator(dev).manual_seed(T)); G = torch.randn(1, T, N, device = dev, dtype = D, generator = torch.Generator(dev).manual_seed(T + 1)); r = []
                    for b in (B, B * 0):
                        x = X.clone().requires_grad_(); b = b.detach().requires_grad_(); y = FL.LoRA_W.apply(x, W, st, A, b, 1.0); dx, da, db = torch.autograd.grad(y, (x, A, b), G); r.append((y.detach().double(), dx.double(), da.double(), db.double()))
                    Ad, Bd = A.detach().to(D).double(), B.detach().to(D).double()
                    row[T] = (round(share(r[0][0] - r[1][0], (X.double() @ Ad.t()) @ Bd.t()), 3), round(share(r[0][1] - r[1][1], (G.double() @ Bd) @ Ad), 3), *(round(((r[0][i] - w).norm() / w.norm()).item(), 5) for i, w in ((2, (G[0].double() @ Bd).t() @ X[0].double()), (3, G[0].double().t() @ (X[0].double() @ Ad.t())))))
                res["train"][f"{lib} {'4bit' if four else '16bit'} {N}x{K} {rel}"] = row; print("SHARE train", lib, "4bit" if four else "16bit", f"{N}x{K}", rel, "by tokens: share in output, in input gradient, error of dA, dB", row, "" if CPU else str(torch.backends.cuda.preferred_blas_library()), flush = True)
if HIP: torch.backends.cuda.preferred_blas_library("cublas")
P = {}; U.get_lora_parameters_bias = lambda p: P["p"]; U._has_active_dora_adapter = lambda p: False
with torch.no_grad():
    for N, K in ((1024, 1024), (3072, 1024), (1024, 3072), (2048, 2048), (8192, 2048)):
        for four in ((False,) if CPU else (False, True)):
            W, st, _ = weight(N, K, four); layer = torch.nn.Linear(1, 1)
            for rel in (1e-2, 1e-3, 2e-4):
                A, B = lora(N, K, 16, rel); row = {}
                for M in (1, 2, 4, 8, "4 apart"):   # apart: rows of a view of a wider buffer, as the MLP leaves them
                    apart = M == "4 apart"; key, M = M, 4 if apart else M; c = e = 0
                    for s in range(24):
                        X = torch.randn(M, 1, K, device = dev, dtype = D, generator = torch.Generator(dev).manual_seed(s)); X = torch.cat([X, X, X], 2)[:, :, :K] if apart else X; o = []
                        for b in (B, B * 0): P["p"] = (W, st, A, b, 1.0, None); o.append(U.fast_linear_forward(layer, X).double())
                        x = (X.double() @ A.detach().to(D).double().t()) @ B.detach().to(D).double().t(); c += ((o[0] - o[1]) * x).sum().item(); e += (x * x).sum().item()
                    row[key] = round(c / e, 3)
                res["decode"][f"{'4bit' if four else '16bit'} {N}x{K} {rel}"] = row; print("SHARE decode", "4bit" if four else "16bit", f"{N}x{K}", rel, "by rows", row, flush = True)
m = sys.modules.get("unsloth.kernels.nf4_lora_rows_hip"); res["one_launch"] = dict(m.STATS) if m else None; print("one launch calls", res["one_launch"])
json.dump(res, open(sys.argv[1], "w"), indent = 1)
sys.exit(0 if res["ok"] else 1)
