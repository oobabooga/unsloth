import re
import time

import torch
import triton
import triton.language as tl

# y = x @ W.T + s * (x @ A.T) @ B.T  ==  x @ (W + s * B @ A).T
#   1. merge_kernel: Wm = W + s * B @ A (rank 16, cheap, leaves Wm warm in L2)
#   2. one large fp16 GEMM with fp32 accumulation: y = x @ Wm.T
# The first call compiles several GEMM variants, checks and times them, and keeps
# the fastest one for this GPU. Later calls go straight to that variant.


@triton.jit
def merge_kernel(
    w_ptr, a_ptr, b_ptr, o_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    offs_n = tl.program_id(0) * BN + tl.arange(0, BN)
    offs_k = tl.program_id(1) * BK + tl.arange(0, BK)
    offs_r = tl.arange(0, R)
    b = tl.load(b_ptr + offs_n[:, None] * R + offs_r[None, :])
    a = tl.load(a_ptr + offs_r[:, None] * K + offs_k[None, :])
    d = tl.dot(b, a, out_dtype=tl.float32)
    offs = offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(o_ptr + offs, (w + s * d).to(tl.float16))


@triton.jit
def gemm_ptr_kernel(
    x_ptr, w_ptr, y_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    width = GROUP * (N // BN)
    pid_m = (pid // width) * GROUP + pid % GROUP
    pid_n = (pid % width) // GROUP

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    xp = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    wp = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        xt = tl.load(xp)
        wt = tl.load(wp)
        acc = tl.dot(xt, tl.trans(wt), acc)
        xp += BK
        wp += BK

    tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def gemm_tma_kernel(
    x_ptr, w_ptr, y_ptr,
    M, N, K,
    NPN: tl.constexpr, K_TILES: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr, WS: tl.constexpr, SUBTILE: tl.constexpr,
):
    pid = tl.program_id(0)
    width = GROUP * NPN
    pid_m = (pid // width) * GROUP + pid % GROUP
    pid_n = (pid % width) // GROUP
    om = pid_m * BM
    on = pid_n * BN

    x_desc = tl.make_tensor_descriptor(
        base=x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK]
    )
    w_desc = tl.make_tensor_descriptor(
        base=w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK]
    )

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K_TILES, warp_specialize=WS):
        xt = x_desc.load([om, k * BK])
        wt = w_desc.load([on, k * BK])
        acc = tl.dot(xt, tl.trans(wt), acc)

    if SUBTILE:
        y_half = tl.make_tensor_descriptor(
            base=y_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN // 2]
        )
        t = tl.reshape(acc, (BM, 2, BN // 2))
        t = tl.permute(t, (0, 2, 1))
        c0, c1 = tl.split(t)
        y_half.store([om, on], c0.to(tl.float16))
        y_half.store([om, on + BN // 2], c1.to(tl.float16))
    else:
        y_desc = tl.make_tensor_descriptor(
            base=y_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN]
        )
        y_desc.store([om, on], acc.to(tl.float16))


def _merge(W, A, B, s):
    N, K = W.shape
    R = A.shape[0]
    BN, BK = 128, 128
    out = torch.empty_like(W)
    merge_kernel[(N // BN, K // BK)](
        W, A, B, out, float(s),
        N=N, K=K, R=R, BN=BN, BK=BK,
        num_warps=4, num_stages=2,
    )
    return out


def _gemm(cand, x, Wm):
    kind, BM, BN, BK, stages, warps, group, subtile = cand
    M, K = x.shape
    N = Wm.shape[0]
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    grid = ((M // BM) * (N // BN),)
    if kind == "ptr":
        gemm_ptr_kernel[grid](
            x, Wm, y,
            M=M, N=N, K=K, BM=BM, BN=BN, BK=BK, GROUP=group,
            num_stages=stages, num_warps=warps,
        )
    else:
        gemm_tma_kernel[grid](
            x, Wm, y, M, N, K,
            NPN=N // BN, K_TILES=K // BK,
            BM=BM, BN=BN, BK=BK, GROUP=group,
            WS=(kind == "ws"), SUBTILE=subtile,
            num_stages=stages, num_warps=warps,
        )
    return y


# (kind, BM, BN, BK, num_stages, num_warps, group, split_epilogue)
_DEFAULT = ("ptr", 128, 128, 64, 3, 4, 8, False)


def _candidates():
    major = torch.cuda.get_device_capability()[0]
    ver = tuple(int(v) for v in re.findall(r"\d+", triton.__version__)[:2])
    has_desc = hasattr(tl, "make_tensor_descriptor")

    cands = [
        _DEFAULT,
        ("ptr", 128, 256, 64, 3, 8, 8, False),
        ("ptr", 256, 128, 64, 3, 8, 8, False),
        ("ptr", 128, 128, 64, 4, 4, 8, False),
        ("ptr", 128, 128, 32, 4, 4, 8, False),
        ("ptr", 128, 256, 32, 4, 8, 8, False),
        ("ptr", 64, 256, 32, 4, 4, 8, False),
    ]
    if major >= 9 and has_desc:
        cands += [
            ("tma", 128, 256, 64, 3, 8, 8, False),
            ("tma", 128, 256, 64, 4, 8, 8, False),
            ("tma", 256, 128, 64, 3, 8, 8, False),
            ("tma", 256, 128, 64, 4, 8, 8, False),
            ("tma", 128, 128, 64, 4, 4, 8, False),
        ]
    if major == 9 and has_desc and ver >= (3, 5):
        cands += [
            ("ws", 128, 256, 64, 3, 8, 8, False),
            ("ws", 128, 256, 64, 4, 8, 8, False),
            ("ws", 256, 128, 64, 3, 8, 8, False),
            ("ws", 256, 128, 64, 4, 8, 8, False),
        ]
    if major >= 10 and has_desc and ver >= (3, 4):
        cands += [
            ("ws", 128, 128, 64, 3, 4, 8, False),
            ("ws", 128, 256, 64, 3, 4, 8, True),
            ("ws", 128, 256, 64, 4, 4, 8, True),
            ("ws", 128, 256, 128, 2, 4, 8, True),
            ("ws", 256, 128, 64, 3, 8, 8, False),
            ("ws", 256, 256, 64, 3, 8, 8, True),
            ("ws", 256, 256, 64, 4, 8, 8, True),
            ("ws", 256, 256, 128, 2, 8, 8, True),
        ]
    return cands


_BEST = {}


def _tune(x, W, A, B, s):
    Wm = _merge(W, A, B, s)
    ref = torch.matmul(x, Wm.t()).float()
    ref_norm = ref.norm()
    best, best_t = _DEFAULT, float("inf")
    for cand in _candidates():
        try:
            y = _gemm(cand, x, Wm)
            err = ((y.float() - ref).norm() / ref_norm).item()
            del y
            if not err < 2e-3:
                continue
            times = []
            for _ in range(12):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = _gemm(cand, x, _merge(W, A, B, s))
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                del y
            times.sort()
            t = times[len(times) // 3]
        except Exception:
            # Variant unsupported by this GPU / Triton version, or out of resources.
            continue
        if t < best_t:
            best, best_t = cand, t
    return best


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    key = (x.device, x.shape, W.shape)
    cand = _BEST.get(key)
    if cand is None:
        cand = _BEST[key] = _tune(x, W, A, B, s)
    return _gemm(cand, x, _merge(W, A, B, s))
