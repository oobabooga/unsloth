"""fp32 attention reference for the MiniMax-H3 video DiT (quality gate REF arm).

H3V_FP32_ATTN=1: F.scaled_dot_product_attention calls shaped like the H3 DiT (4-D [B, H, S, D], bf16/fp16 on the GPU,
56 heads, head dim 128, no dropout / causal / gqa) run through the opaque custom op h3vref::fp32_attn: q / k / v
upcast to fp32, chunked math softmax attention in fp32 (masked calls add the mask), result cast back. Everything else
passes through. Every 500 replaced calls it writes FP32_ATTN_STATS with the counts to stderr (never stdout)."""
import os
import sys
import threading

STATS = {"replaced": 0, "masked": 0, "long": 0}
_LOCK = threading.Lock()
_EFF: dict = {}  # fp32 efficient-attention kernel: validated once, else chunked fp32 math


def _bump(masked, long_):
    with _LOCK:
        STATS["replaced"] += 1
        STATS["masked"] += int(masked)
        STATS["long"] += int(long_)
        n = STATS["replaced"]
    if n % 500 == 0 or n <= 3:
        sys.stderr.write(f"FP32_ATTN_STATS {dict(STATS)}\n")
        sys.stderr.flush()


def install():
    import torch
    import torch.nn.functional as F
    from typing import Optional

    orig = F.scaled_dot_product_attention
    aten = torch.ops.aten

    @torch.library.custom_op("h3vref::fp32_attn", mutates_args = ())
    def fp32_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor],
                  scale: float) -> torch.Tensor:
        sc = (q.shape[-1] ** -0.5) if scale <= 0 else scale
        _bump(mask is not None, q.shape[2] >= 4096)
        if mask is None and _EFF.get("ok") is not False:
            qf, kf, vf = q.float(), k.float(), v.float()
            try:
                out = aten._scaled_dot_product_efficient_attention(qf, kf, vf, None, False, scale = sc)[0]
                if "ok" not in _EFF:  # validate once against fp32 math on a query slice
                    a = torch.softmax(torch.matmul(qf[:, :, :256] * sc, kf.transpose(-1, -2)), dim = -1)
                    ref = torch.matmul(a, vf)
                    err = float((out[:, :, :256] - ref).norm() / ref.norm())
                    _EFF["ok"] = err < 1e-4
                    _EFF["err"] = err
                    sys.stderr.write(f"FP32_ATTN_EFFICIENT ok={_EFF['ok']} rel_l2={err:.3e}\n")
                    sys.stderr.flush()
                if _EFF["ok"]:
                    return out.to(q.dtype).contiguous()
            except Exception as exc:  # noqa: BLE001
                _EFF["ok"] = False
                sys.stderr.write(f"FP32_ATTN_EFFICIENT unavailable: {repr(exc)[:200]}\n")
                sys.stderr.flush()
        kf, vf = k.float(), v.float()
        out = torch.empty(q.shape[:-1] + (v.shape[-1],), dtype = torch.float32, device = q.device)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[:, None, None, :]
            elif mask.ndim == 3:
                mask = mask[:, None]
        step = 1024
        for s in range(0, q.shape[2], step):
            a = torch.matmul(q[:, :, s:s + step].float() * sc, kf.transpose(-1, -2))
            if mask is not None:
                mm = mask[..., s:s + step, :] if mask.shape[-2] != 1 else mask
                a = a.masked_fill(~mm, float("-inf")) if mm.dtype == torch.bool else a + mm.float()
            out[:, :, s:s + step] = torch.matmul(torch.softmax(a, dim = -1), vf)
            del a
        return out.to(q.dtype).contiguous()

    @fp32_attn.register_fake
    def _(q, k, v, mask, scale):
        return q.new_empty(q.shape[:-1] + (v.shape[-1],))

    def sdpa(query, key, value, attn_mask = None, dropout_p = 0.0, is_causal = False, scale = None,
             enable_gqa = False, **kw):
        ok = (not kw and not dropout_p and not is_causal and not enable_gqa and query.dim() == 4
              and key.dim() == 4 and query.dtype in (torch.bfloat16, torch.float16) and query.is_cuda
              and query.shape[1] == 56 and key.shape[1] == 56 and query.shape[-1] == 128)
        if not ok:
            extra = dict(kw)
            if enable_gqa:
                extra["enable_gqa"] = enable_gqa
            return orig(query, key, value, attn_mask = attn_mask, dropout_p = dropout_p, is_causal = is_causal,
                        scale = scale, **extra)
        return torch.ops.h3vref.fp32_attn(query, key, value, attn_mask, -1.0 if scale is None else float(scale))

    F.scaled_dot_product_attention = sdpa
    torch.nn.functional.scaled_dot_product_attention = sdpa
    sys.stderr.write(f"FP32_ATTN_INSTALLED pid {os.getpid()}\n")
