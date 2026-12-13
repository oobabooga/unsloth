#!/usr/bin/env python3
"""WG1 cell: CPU batch invariance of float32 bmm/baddbmm and of Muon Newton-Schulz stacks. JSON to argv[2]."""
import hashlib, importlib.util, json, os, sys
import torch

ck, out = sys.argv[1], sys.argv[2]
r = {"threads": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
     "mkldnn": torch.backends.mkldnn.is_available(), "mkl": torch.backends.mkl.is_available(),
     "cpu_cap": torch.backends.cpu.get_cpu_capability(), "config": torch.__config__.show(),
     "parallel": torch.__config__.parallel_info(), "torch": torch.__version__,
     "fp32_prec": torch.get_float32_matmul_precision(),
     "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "MKL_CBWR")}}
spec = importlib.util.spec_from_file_location("wg1_muon", os.path.join(ck, "unsloth", "optimizers", "muon.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def h(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()[:12]


def raw(m, n, k):
    g = torch.Generator().manual_seed(m * 131 + n)
    Y = torch.randn(k, m, n, generator = g)
    Y = Y / Y.norm(dim = (-2, -1), keepdim = True)
    res = {}
    full = torch.bmm(Y, Y.mT)
    res["bmm_k_vs_1"] = all(torch.equal(full[i], torch.bmm(Y[i:i + 1], Y[i:i + 1].mT)[0]) for i in range(k))
    res["bmm_vs_mm"] = all(torch.equal(full[i], Y[i] @ Y[i].mT) for i in range(k))
    res["bmm_k_vs_half"] = torch.equal(full[: k // 2], torch.bmm(Y[: k // 2], Y[: k // 2].mT)) if k >= 2 else None
    A = full
    B = torch.baddbmm(A, A, A, beta = -4.7750, alpha = 2.0315)
    res["baddbmm_k_vs_1"] = all(torch.equal(B[i], torch.baddbmm(A[i:i + 1], A[i:i + 1], A[i:i + 1], beta = -4.7750, alpha = 2.0315)[0]) for i in range(k))
    res["baddbmm_vs_addmm"] = all(torch.equal(B[i], torch.addmm(A[i], A[i], A[i], beta = -4.7750, alpha = 2.0315)) for i in range(k))
    C = torch.baddbmm(Y, B, Y, beta = 3.4445)
    res["baddbmm_Y_k_vs_1"] = all(torch.equal(C[i], torch.baddbmm(Y[i:i + 1], B[i:i + 1], Y[i:i + 1], beta = 3.4445)[0]) for i in range(k))
    res["max_abs_bmm_vs_mm"] = max(float((full[i] - Y[i] @ Y[i].mT).abs().max()) for i in range(k))
    return res


def ns(m, n, k):
    g = torch.Generator().manual_seed(m * 7 + n)
    X = torch.randn(k, m, n, generator = g)
    args = (M.DEFAULT_NS_COEFFICIENTS, M.DEFAULT_NS_STEPS, M.DEFAULT_EPS, torch.float32, False)
    full = M._orthogonalize_owned([X.clone()], *args)
    singles = [M._orthogonalize_owned([X[i:i + 1].clone()], *args)[0] for i in range(k)]
    halves = M._orthogonalize_owned([X[: max(1, k // 2)].clone()], *args)
    return {"k_vs_1": [bool(torch.equal(full[i], singles[i])) for i in range(k)],
            "k_vs_half": bool(torch.equal(full[: max(1, k // 2)], halves)),
            "max_abs": max(float((full[i] - singles[i]).abs().max()) for i in range(k)),
            "repeat_same": bool(torch.equal(full, M._orthogonalize_owned([X.clone()], *args)))}


cases = [(32, 48, 2), (48, 48, 2), (48, 48, 3), (16, 48, 4), (16, 24, 4), (24, 40, 2), (48, 48, 8), (128, 128, 4)]
for threads in (None, 1):
    if threads:
        torch.set_num_threads(threads)
    key = f"threads_{torch.get_num_threads()}"
    r[key] = {"raw": {f"{m}x{n}x{k}": raw(m, n, k) for m, n, k in cases},
              "ns": {f"{m}x{n}x{k}": ns(m, n, k) for m, n, k in cases}}
def micro():
    res = {}
    g = torch.Generator().manual_seed(5)
    for shape in ((48, 32), (32, 48), (48, 48), (4, 16, 24)):
        p = torch.randn(shape, generator = g) * 0.1
        O = torch.randn(shape, generator = g)
        Ot = O.mT.contiguous().mT
        buf = torch.empty(O.numel() + 3)
        Om = buf[3:].view(shape)
        Om.copy_(O)
        alpha = -0.02 * 0.2 * (max(shape[-2:]) ** 0.5)
        ref = p.clone().add_(O, alpha = alpha)
        res[str(shape)] = {"T_vs_contig": torch.equal(ref, p.clone().add_(Ot, alpha = alpha)),
                           "misaligned_vs_contig": torch.equal(ref, p.clone().add_(Om, alpha = alpha)),
                           "foreach_T_vs_contig": torch.equal(ref, torch._foreach_add([p.clone()], [Ot], alpha = alpha)[0]),
                           "Ot_contig": Ot.is_contiguous()}
    return res


r["micro"] = micro()
with open(out, "w", encoding = "utf-8") as f:
    json.dump(r, f, indent = 1, default = str)
