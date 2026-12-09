"""Candidate rotq kernels for the RDNA W8A8 path (bench only; torch-free import)."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize = ["M"])
def rotq_base(
    x_ptr, h_ptr, q_ptr, s_ptr, M, NG, stride_xm,
    G: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, ROWS: tl.constexpr, ROWS_P2: tl.constexpr,
    ROT: tl.constexpr,
):
    # Verbatim copy of Studio's rotq_rows at origin/main d7502d7df.
    pid = tl.program_id(0)
    t = tl.arange(0, BLOCK_M)
    lr = t // NG
    gi = t % NG
    row = pid.to(tl.int64) * ROWS + lr
    live = (lr < ROWS) & (row < M)
    row_c = tl.where(live, row, 0)
    offs_n = tl.arange(0, G)
    if ROT:
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, G), dtype = tl.float32)
        a_ptrs = x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_k[None, :]
        h_ptrs = h_ptr + offs_k[:, None] * G + offs_n[None, :]
        for _k in range(0, G // BLOCK_K):
            a = tl.load(a_ptrs, mask = live[:, None], other = 0.0)
            acc = tl.dot(a, tl.load(h_ptrs), acc, out_dtype = tl.float32)
            a_ptrs += BLOCK_K
            h_ptrs += BLOCK_K * G
        z = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        z = tl.load(
            x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_n[None, :],
            mask = live[:, None], other = 0.0,
        ).to(tl.float32)
    j = tl.arange(0, ROWS_P2)
    sel = lr[:, None] == j[None, :]
    amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
    s = tl.maximum(amax, 1e-12) * 0.007874015748031496
    inv = (1.0 / s.to(tl.float64)).to(tl.float32)
    inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
    p = (z * inv_t[:, None] + 12582912.0) - 12582912.0
    p = tl.minimum(tl.maximum(p, -127.0), 127.0)
    tl.store(
        q_ptr + row_c[:, None] * (NG * G) + gi[:, None] * G + offs_n[None, :],
        p.to(tl.int8), mask = live[:, None],
    )
    srow = pid.to(tl.int64) * ROWS + j
    tl.store(s_ptr + srow, s, mask = (j < ROWS) & (srow < M))


@triton.jit
def _hadamard_tile(k0, BLOCK_K: tl.constexpr, G: tl.constexpr, dtype: tl.constexpr):
    """[BLOCK_K, G] rows k0.. of the ConvRot Hadamard (kron power of H4, entries +-G**-0.5), built from indices:
    the same values build_convrot_hadamard stores, so the dot sees identical operands."""
    kk = k0 + tl.arange(0, BLOCK_K)[:, None]
    nn = tl.arange(0, G)[None, :]
    b = kk ^ nn
    t = b & (b >> 1) & 0x5555
    t = t ^ (t >> 2)
    t = t ^ (t >> 4)
    t = t ^ (t >> 8)
    neg = (t & 1) != 0
    # G is a power of 4: G**-0.5 = 2**-(log4 G), exact in bf16 / fp16.
    scale: tl.constexpr = 1.0 / (G ** 0.5)
    return tl.where(neg, -scale, scale).to(dtype)


@triton.jit(do_not_specialize = ["M"])
def rotq_v2(
    x_ptr, h_ptr, q_ptr, s_ptr, M, stride_xm,
    NG: tl.constexpr, G: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, ROWS: tl.constexpr,
    ROWS_P2: tl.constexpr, ROT: tl.constexpr, HGEN: tl.constexpr, PACK: tl.constexpr,
):
    pid = tl.program_id(0)
    t = tl.arange(0, BLOCK_M)
    lr = t // NG
    gi = t % NG
    row = pid.to(tl.int64) * ROWS + lr
    live = (lr < ROWS) & (row < M)
    row_c = tl.where(live, row, 0)
    offs_n = tl.arange(0, G)
    if ROT:
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, G), dtype = tl.float32)
        a_ptrs = x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_k[None, :]
        h_ptrs = h_ptr + offs_k[:, None] * G + offs_n[None, :]
        for kb in range(0, G // BLOCK_K):
            a = tl.load(a_ptrs, mask = live[:, None], other = 0.0)
            if HGEN:
                h = _hadamard_tile(kb * BLOCK_K, BLOCK_K, G, x_ptr.dtype.element_ty)
            else:
                h = tl.load(h_ptrs)
            acc = tl.dot(a, h, acc, out_dtype = tl.float32)
            a_ptrs += BLOCK_K
            h_ptrs += BLOCK_K * G
        z = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        z = tl.load(
            x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_n[None, :],
            mask = live[:, None], other = 0.0,
        ).to(tl.float32)
    j = tl.arange(0, ROWS_P2)
    sel = lr[:, None] == j[None, :]
    amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
    s = tl.maximum(amax, 1e-12) * 0.007874015748031496
    inv = (1.0 / s.to(tl.float64)).to(tl.float32)
    inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
    p = (z * inv_t[:, None] + 12582912.0) - 12582912.0
    p = tl.minimum(tl.maximum(p, -127.0), 127.0)
    if PACK:
        # Four codes per int32 (little endian): word stores instead of byte stores from the WMMA layout.
        pi = tl.reshape(p.to(tl.int32) & 0xFF, (BLOCK_M, G // 4, 4))
        sh = tl.arange(0, 4) * 8
        w = tl.sum(pi << sh[None, None, :], axis = 2)
        offs_w = tl.arange(0, G // 4)
        q32 = q_ptr.to(tl.pointer_type(tl.int32))
        tl.store(q32 + row_c[:, None] * (NG * G // 4) + gi[:, None] * (G // 4) + offs_w[None, :], w,
                 mask = live[:, None])
    else:
        tl.store(
            q_ptr + row_c[:, None] * (NG * G) + gi[:, None] * G + offs_n[None, :],
            p.to(tl.int8), mask = live[:, None],
        )
    srow = pid.to(tl.int64) * ROWS + j
    tl.store(s_ptr + srow, s, mask = (j < ROWS) & (srow < M))


@triton.jit
def _rot_part(x_ptr, h_ptr, pid, M, stride_xm, ROWS: tl.constexpr, NP: tl.constexpr, GOFF: tl.constexpr,
              L: tl.constexpr, G: tl.constexpr, BLOCK_K: tl.constexpr, HGEN: tl.constexpr):
    """Rotate groups GOFF..GOFF+NP of ROWS rows laid out as L lanes (row, group): (z, lr, gi, live, row_c)."""
    t = tl.arange(0, L)
    lr = t // NP
    gi = GOFF + t % NP
    row = pid.to(tl.int64) * ROWS + lr
    live = (lr < ROWS) & (row < M)
    row_c = tl.where(live, row, 0)
    offs_n = tl.arange(0, G)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((L, G), dtype = tl.float32)
    a_ptrs = x_ptr + row_c[:, None] * stride_xm + gi[:, None] * G + offs_k[None, :]
    h_ptrs = h_ptr + offs_k[:, None] * G + offs_n[None, :]
    for kb in range(0, G // BLOCK_K):
        a = tl.load(a_ptrs, mask = live[:, None], other = 0.0)
        if HGEN:
            h = _hadamard_tile(kb * BLOCK_K, BLOCK_K, G, x_ptr.dtype.element_ty)
        else:
            h = tl.load(h_ptrs)
        acc = tl.dot(a, h, acc, out_dtype = tl.float32)
        a_ptrs += BLOCK_K
        h_ptrs += BLOCK_K * G
    z = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    return z, lr, gi, live, row_c


@triton.jit
def _row_amax(z, lr, ROWS_P2: tl.constexpr):
    j = tl.arange(0, ROWS_P2)
    sel = lr[:, None] == j[None, :]
    return tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)


@triton.jit
def _quant_store(z, inv, lr, gi, live, row_c, q_ptr, K: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                 ROWS_P2: tl.constexpr, PACK: tl.constexpr):
    j = tl.arange(0, ROWS_P2)
    sel = lr[:, None] == j[None, :]
    inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
    p = (z * inv_t[:, None] + 12582912.0) - 12582912.0
    p = tl.minimum(tl.maximum(p, -127.0), 127.0)
    if PACK:
        pi = tl.reshape(p.to(tl.int32) & 0xFF, (L, G // 4, 4))
        sh = tl.arange(0, 4) * 8
        w = tl.sum(pi << sh[None, None, :], axis = 2)
        offs_w = tl.arange(0, G // 4)
        q32 = q_ptr.to(tl.pointer_type(tl.int32))
        tl.store(q32 + row_c[:, None] * (K // 4) + gi[:, None] * (G // 4) + offs_w[None, :], w, mask = live[:, None])
    else:
        offs_n = tl.arange(0, G)
        tl.store(q_ptr + row_c[:, None] * K + gi[:, None] * G + offs_n[None, :], p.to(tl.int8), mask = live[:, None])


@triton.jit(do_not_specialize = ["M"])
def rotq_dense(
    x_ptr, h_ptr, q_ptr, s_ptr, M, stride_xm,
    NG: tl.constexpr, NA: tl.constexpr, G: tl.constexpr, BLOCK_K: tl.constexpr, ROWS: tl.constexpr,
    LA: tl.constexpr, LB: tl.constexpr, ROWS_P2: tl.constexpr, HGEN: tl.constexpr, PACK: tl.constexpr,
):
    """ROWS whole rows per program, groups split into a power-of-two part (NA groups, LA = ROWS * NA lanes) and the
    rest (NG - NA groups, LB lanes, LB = 0 when none): no lane carries a padded group except LB's pow2 round-up."""
    pid = tl.program_id(0)
    za, lra, gia, livea, rowa = _rot_part(x_ptr, h_ptr, pid, M, stride_xm, ROWS, NA, 0, LA, G, BLOCK_K, HGEN)
    amax = _row_amax(za, lra, ROWS_P2)
    if LB > 0:
        zb, lrb, gib, liveb, rowb = _rot_part(x_ptr, h_ptr, pid, M, stride_xm, ROWS, NG - NA, NA, LB, G, BLOCK_K,
                                              HGEN)
        amax = tl.maximum(amax, _row_amax(zb, lrb, ROWS_P2))
    s = tl.maximum(amax, 1e-12) * 0.007874015748031496
    inv = (1.0 / s.to(tl.float64)).to(tl.float32)
    _quant_store(za, inv, lra, gia, livea, rowa, q_ptr, NG * G, LA, G, ROWS_P2, PACK)
    if LB > 0:
        _quant_store(zb, inv, lrb, gib, liveb, rowb, q_ptr, NG * G, LB, G, ROWS_P2, PACK)
    j = tl.arange(0, ROWS_P2)
    srow = pid.to(tl.int64) * ROWS + j
    tl.store(s_ptr + srow, s, mask = (j < ROWS) & (srow < M))
