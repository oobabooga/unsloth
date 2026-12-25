# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""softmax(Q K^T) V for one new token per row on Radeon cards, with K and V read in place.

torch's attention on Radeon is built for many query rows: for a single one it repeats K / V for grouped heads and leaves
most of the card idle. Here each query head is one program that streams its K and V once and keeps the running softmax in
float32. UNSLOTH_ROCM_TOKEN_ATTENTION=0 turns this off, "all" tries every Radeon."""

import os

import torch

try:
    import triton
    import triton.language as tl
    if getattr(triton, "__name__", None) != "triton":
        triton = None
except Exception:
    triton = None

__all__ = ["token_attention", "STATS"]

ENV = "UNSLOTH_ROCM_TOKEN_ATTENTION"
STATS = {"calls": 0}
_BLOCK, _WARPS = 32, 2  # cache rows one step reads, warps of a program


if triton is not None:

    @triton.jit(do_not_specialize = ["length", "heads"])
    def _token_attention_kernel(
        q_ptr,  # [batch, heads, D]
        k_ptr,
        v_ptr,
        keep_ptr,  # [batch or 1, length], 0 for padding
        out_ptr,  # [batch, heads, D]
        scale,
        length,
        heads,
        stride_batch,  # of K and V
        stride_head,
        stride_row,
        stride_keep,
        GROUPS: tl.constexpr,  # query heads that share one K / V head
        D: tl.constexpr,  # head dimension
        BLOCK: tl.constexpr,
        MASKED: tl.constexpr,
    ):
        batch, head = tl.program_id(0) // heads, tl.program_id(0) % heads
        dims, rows = tl.arange(0, D), tl.arange(0, BLOCK)
        at_q = tl.program_id(0) * D + dims
        # Q * scale before the product: it overflows later than (Q K^T) * scale.
        q = tl.load(q_ptr + at_q).to(tl.float32) * scale
        kv = batch.to(tl.int64) * stride_batch + (head // GROUPS) * stride_head
        top = float("-inf")
        total = 0.0
        acc = tl.zeros((D,), tl.float32)
        for start in range(0, length, BLOCK):
            at = start + rows
            on = at < length
            if MASKED:
                on = on & (tl.load(keep_ptr + batch * stride_keep + at, mask = on, other = 0) != 0)
            cell = kv + at.to(tl.int64)[:, None] * stride_row + dims[None, :]
            k = tl.load(k_ptr + cell, mask = on[:, None], other = 0).to(tl.float32)
            v = tl.load(v_ptr + cell, mask = on[:, None], other = 0).to(tl.float32)
            s = tl.where(on, tl.sum(k * q[None, :], 1), float("-inf"))
            now = tl.maximum(top, tl.max(s, 0))
            base = tl.where(now > float("-inf"), now, 0.0)
            p = tl.where(on, tl.exp(s - base), 0.0)
            fade = tl.where(top > float("-inf"), tl.exp(top - base), 0.0)
            acc = acc * fade + tl.sum(p[:, None] * v, 0)
            total = total * fade + tl.sum(p, 0)
            top = now
        tl.store(out_ptr + at_q, (acc / total).to(out_ptr.dtype.element_ty))


def token_attention(query, key, value, keep, scale, block = _BLOCK, warps = _WARPS):
    """query [batch, heads, 1, D]; key, value [batch, kv_heads, rows, D] with the same strides; keep None or bool
    [batch or 1, rows]. Returns [batch, heads, 1, D]."""
    batch, heads, _, dim = query.shape
    q = query.reshape(batch, heads, dim).contiguous()
    out = torch.empty_like(q)
    masked = keep is not None
    _token_attention_kernel[(batch * heads,)](
        q, key, value, keep.contiguous().view(torch.uint8) if masked else q, out, scale, key.shape[2], heads,
        key.stride(0), key.stride(1), key.stride(2), keep.shape[1] if masked and keep.shape[0] > 1 else 0,
        GROUPS = heads // key.shape[1], D = dim, BLOCK = block, MASKED = masked, num_warps = warps,
    )  # fmt: skip
    STATS["calls"] += 1
    return out.view(batch, heads, 1, dim)
