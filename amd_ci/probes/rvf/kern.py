"""Candidate ROCm VAE norm kernels: layout-preserving (NCHW / NCDHW contiguous in, same layout out), fp32 math, one
rounding. RMS: one program per BLOCK_S pixels, two passes over C (sum of squares, then scale + SiLU), coalesced along
the contiguous spatial axis. GroupNorm: split partial Welford stats per (sample, group) chunk, then a combine + apply
kernel over the same chunks (each element read twice, written once)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

COUNT = {"rms": 0, "gn": 0, "fallback": 0}


@triton.jit
def _rms_nchw(x_ptr, out_ptr, g_ptr, b_ptr, C, S, scale,
              HAS_BIAS: tl.constexpr, ACT: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    smask = s < S
    base = n.to(tl.int64) * C * S
    acc = tl.zeros([BLOCK_S], dtype = tl.float32)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        m = (c < C)[:, None] & smask[None, :]
        off = base + c.to(tl.int64)[:, None] * S + s[None, :]
        v = tl.load(x_ptr + off, mask = m, other = 0.0).to(tl.float32)
        acc += tl.sum(v * v, axis = 0)
    inv = scale / tl.maximum(tl.sqrt(acc), 1e-12)  # F.normalize: x / max(||x||_2, 1e-12)
    for c0 in range(0, C, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        cm = c < C
        m = cm[:, None] & smask[None, :]
        off = base + c.to(tl.int64)[:, None] * S + s[None, :]
        v = tl.load(x_ptr + off, mask = m, other = 0.0).to(tl.float32)
        g = tl.load(g_ptr + c, mask = cm, other = 0.0).to(tl.float32)
        y = v * inv[None, :] * g[:, None]
        if HAS_BIAS:
            y += tl.load(b_ptr + c, mask = cm, other = 0.0).to(tl.float32)[:, None]
        if ACT:
            y = y / (1.0 + tl.exp(-y))
        tl.store(out_ptr + off, y.to(out_ptr.dtype.element_ty), mask = m)


@triton.jit
def _gn_part(x_ptr, pn_ptr, pmean_ptr, pm2_ptr, L, CHUNK, NSPLIT, BLOCK: tl.constexpr):
    sp = tl.program_id(0)
    row = tl.program_id(1)  # sample * G + group: a group is one contiguous run of CPG * S elements in NCHW
    base = row.to(tl.int64) * L
    start = sp * CHUNK
    end = tl.minimum(start + CHUNK, L)
    zero = tl.sum(tl.zeros([BLOCK], dtype = tl.float32), axis = 0)
    cnt = zero
    mean = zero
    m2 = zero
    for o in range(start, end, BLOCK):
        i = o + tl.arange(0, BLOCK)
        msk = i < end
        v = tl.load(x_ptr + base + i, mask = msk, other = 0.0).to(tl.float32)
        nt = tl.sum(msk.to(tl.float32), axis = 0)
        tmean = tl.sum(v, axis = 0) / nt
        d = tl.where(msk, v - tmean, 0.0)
        tm2 = tl.sum(d * d, axis = 0)
        tot = cnt + nt
        delta = tmean - mean
        mean = mean + delta * (nt / tot)
        m2 = m2 + tm2 + delta * delta * (cnt * nt / tot)
        cnt = tot
    slot = row.to(tl.int64) * NSPLIT + sp
    tl.store(pn_ptr + slot, cnt)
    tl.store(pmean_ptr + slot, mean)
    tl.store(pm2_ptr + slot, m2)


@triton.jit
def _gn_apply(x_ptr, out_ptr, pn_ptr, pmean_ptr, pm2_ptr, w_ptr, b_ptr, L, S, CHUNK, NSPLIT, G, CPG, eps,
              ACT: tl.constexpr, BLOCK: tl.constexpr, SPLIT_P2: tl.constexpr):
    sp = tl.program_id(0)
    row = tl.program_id(1)
    k = tl.arange(0, SPLIT_P2)
    km = k < NSPLIT
    pslot = row.to(tl.int64) * NSPLIT + k
    n = tl.load(pn_ptr + pslot, mask = km, other = 0.0)
    mu = tl.load(pmean_ptr + pslot, mask = km, other = 0.0)
    m2 = tl.load(pm2_ptr + pslot, mask = km, other = 0.0)
    ntot = tl.sum(n, axis = 0)
    mean = tl.sum(n * mu, axis = 0) / ntot
    dm = mu - mean
    var = tl.sum(m2 + n * dm * dm, axis = 0) / ntot
    rstd = 1.0 / tl.sqrt(var + eps)
    g = row % G
    base = row.to(tl.int64) * L
    start = sp * CHUNK
    end = tl.minimum(start + CHUNK, L)
    for o in range(start, end, BLOCK):
        i = o + tl.arange(0, BLOCK)
        msk = i < end
        v = tl.load(x_ptr + base + i, mask = msk, other = 0.0).to(tl.float32)
        ch = g * CPG + i // S
        w = tl.load(w_ptr + ch, mask = msk, other = 0.0).to(tl.float32)
        b = tl.load(b_ptr + ch, mask = msk, other = 0.0).to(tl.float32)
        a = rstd * w
        y = v * a + (b - mean * a)
        if ACT:
            y = y / (1.0 + tl.exp(-y))
        tl.store(out_ptr + base + i, y.to(out_ptr.dtype.element_ty), mask = msk)


def _p2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def rms_ok(x) -> bool:
    return x.is_cuda and x.dim() in (4, 5) and x.is_contiguous() and x.dtype in (torch.float16, torch.bfloat16,
                                                                                    torch.float32) and x.numel() > 0


def rms_norm_act(x, gamma, bias, scale: float, act: bool, block_s: int = 256, block_c: int = 8, warps: int = 4):
    """``silu?(F.normalize(x, dim=1) * scale * gamma + bias)`` for a contiguous (N, C, *spatial) tensor."""
    n, c = x.shape[:2]
    s = x.numel() // (n * c)
    out = torch.empty_like(x)
    g = gamma.reshape(-1)
    has_bias = isinstance(bias, torch.Tensor)
    b = bias.reshape(-1) if has_bias else g
    grid = (triton.cdiv(s, block_s), n)
    _rms_nchw[grid](x, out, g, b, c, s, float(scale), HAS_BIAS = has_bias, ACT = bool(act), BLOCK_S = block_s,
                    BLOCK_C = block_c, num_warps = warps)
    COUNT["rms"] += 1
    return out


def gn_ok(x, groups: int) -> bool:
    return (x.is_cuda and x.dim() >= 3 and x.is_contiguous() and x.shape[1] % groups == 0
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.numel() > 0)


def group_norm_act(x, weight, bias, groups: int, eps: float, act: bool, block: int = 2048, target: int = 512,
                   warps: int = 8):
    n, c = x.shape[:2]
    s = x.numel() // (n * c)
    cpg = c // groups
    L = cpg * s
    rows = n * groups
    nsplit = max(1, min(256, triton.cdiv(target, rows), triton.cdiv(L, block)))
    chunk = triton.cdiv(triton.cdiv(L, nsplit), block) * block
    nsplit = triton.cdiv(L, chunk)
    part = torch.empty((3, rows * nsplit), dtype = torch.float32, device = x.device)
    _gn_part[(nsplit, rows)](x, part[0], part[1], part[2], L, chunk, nsplit, BLOCK = block, num_warps = warps)
    out = torch.empty_like(x)
    _gn_apply[(nsplit, rows)](x, out, part[0], part[1], part[2], weight, bias, L, s, chunk, nsplit, groups, cpg,
                              float(eps), ACT = bool(act), BLOCK = block, SPLIT_P2 = _p2(nsplit), num_warps = warps)
    COUNT["gn"] += 1
    return out


# ---- in-process install on a diffusers VAE decoder (bench only) -------------------------------------------------

def _is_rms(m) -> bool:
    return type(m).__name__.endswith("RMS_norm") and hasattr(m, "gamma") and getattr(m, "channel_first", False)


def _rms_fwd(norm, act: bool, cfg: dict):
    import torch.nn.functional as F

    def fwd(x):
        if not rms_ok(x):
            COUNT["fallback"] += 1
            y = type(norm).forward(norm, x)
            return F.silu(y) if act else y
        return rms_norm_act(x, norm.gamma, norm.bias, norm.scale, act, **cfg)
    return fwd


def _gn_fwd(norm, act: bool, cfg: dict):
    import torch.nn.functional as F

    def fwd(x):
        if not gn_ok(x, norm.num_groups) or norm.weight is None:
            COUNT["fallback"] += 1
            y = F.group_norm(x, norm.num_groups, norm.weight, norm.bias, norm.eps)
            return F.silu(y) if act else y
        return group_norm_act(x, norm.weight, norm.bias, norm.num_groups, norm.eps, act, **cfg)
    return fwd


def install_decoder(vae, rms_cfg: dict | None = None, gn_cfg: dict | None = None) -> dict:
    """Norm + following SiLU fused where the SiLU module only ever follows the norms (diffusers residual blocks with
    no temb, decoder head); other norms fused without the activation. Returns counts by kind."""
    rms_cfg = rms_cfg or {}
    gn_cfg = gn_cfg or {}
    dec = vae.decoder
    done = set()
    stats = {"rms_act": 0, "rms": 0, "gn_act": 0, "gn": 0}

    def fuse(norm, act):
        if _is_rms(norm):
            norm.forward = _rms_fwd(norm, act, rms_cfg)
            stats["rms_act" if act else "rms"] += 1
        elif isinstance(norm, torch.nn.GroupNorm):
            norm.forward = _gn_fwd(norm, act, gn_cfg)
            stats["gn_act" if act else "gn"] += 1
        else:
            return False
        done.add(id(norm))
        return True

    owners_of: dict = {}
    for m in dec.modules():
        for nm in ("nonlinearity", "conv_act"):
            a = getattr(m, nm, None)
            if isinstance(a, torch.nn.Module):
                owners_of[id(a)] = owners_of.get(id(a), 0) + 1

    def pair(owner, norms, act_name):
        actm = getattr(owner, act_name, None)
        if not isinstance(actm, torch.nn.SiLU) or owners_of.get(id(actm), 0) != 1:
            return
        if getattr(owner, "time_emb_proj", None) is not None:
            return
        ns = [getattr(owner, k, None) for k in norms]
        if all(n is not None and (_is_rms(n) or isinstance(n, torch.nn.GroupNorm)) for n in ns):
            for n in ns:
                fuse(n, True)
            actm.forward = lambda x: x
            stats.setdefault("silu_folded", 0)
            stats["silu_folded"] += 1

    for m in dec.modules():
        if hasattr(m, "norm1") and hasattr(m, "norm2"):
            pair(m, ("norm1", "norm2"), "nonlinearity")
    if hasattr(dec, "norm_out"):
        pair(dec, ("norm_out",), "nonlinearity")
    if hasattr(dec, "conv_norm_out"):
        pair(dec, ("conv_norm_out",), "conv_act")
    for m in dec.modules():
        if id(m) not in done and (_is_rms(m) or isinstance(m, torch.nn.GroupNorm)):
            fuse(m, False)
    return stats
