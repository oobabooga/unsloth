"""High-precision Qwen-Image-2.1 attention for the reference arm: bf16 projections (the checkpoint's weights, as in
every arm), then q/k RMSNorm, RoPE and attention (softmax included) all in fp32, rounded to bf16 once before the
output projection. Prefix K/V are cached in fp32. Query-chunked so 1536 / 2048 px fit."""
from __future__ import annotations

import torch

CALLS = {"n": 0}
CHUNK = 1024


def _norm(x, norm):
    w = norm.weight.float() if getattr(norm, "weight", None) is not None else None
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + float(norm.eps))
    return y * w if w is not None else y


def _rope(x, freqs):
    # diffusers apply_rotary_emb_qwen(use_real=False), kept in fp32 / complex64 throughout
    xc = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs.unsqueeze(1)).flatten(3)


def _attend(q, k, v, mask):
    """q (B, Sq, H, D), k / v (B, Sk, H, D) fp32; mask None, bool (True attends) or additive, SDPA broadcasting."""
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    scale = q.shape[-1] ** -0.5
    out = torch.empty_like(q)
    sq = q.shape[2]
    kt = k.transpose(-1, -2)
    for s in range(0, sq, CHUNK):
        e = min(sq, s + CHUNK)
        sc = torch.matmul(q[:, :, s:e], kt) * scale
        if mask is not None:
            m = mask
            if m.dim() >= 2 and m.shape[-2] == sq and sq > 1:
                m = m[..., s:e, :]
            if m.dtype == torch.bool:
                sc = sc.masked_fill(~m, float("-inf"))
            else:
                sc = sc + m.float()
        p = torch.softmax(sc, dim = -1).nan_to_num(0.0)
        out[:, :, s:e] = torch.matmul(p, v)
    return out.transpose(1, 2)


class RefProcessor:
    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, attention_mask = None, rotary_emb = None, layer_cache = None,
                 kv_cache_mode = None, cache_write_slice = None, segments = None, key_valid = None, **_kw):
        CALLS["n"] += 1
        head_dim = attn.inner_dim // attn.heads
        q = attn.to_q(hidden_states).unflatten(-1, (-1, head_dim)).float()
        k = attn.to_k(hidden_states).unflatten(-1, (-1, head_dim)).float()
        v = attn.to_v(hidden_states).unflatten(-1, (-1, head_dim)).float()
        q = _norm(q, attn.norm_q)
        k = _norm(k, attn.norm_k)
        if rotary_emb is not None:
            q = _rope(q, rotary_emb)
            k = _rope(k, rotary_emb)
        if layer_cache is not None:
            if kv_cache_mode == "extract" and cache_write_slice is not None:
                layer_cache.store(k[:, cache_write_slice].clone(), v[:, cache_write_slice].clone())
            elif kv_cache_mode == "cached":
                ck, cv = layer_cache.get()
                k = torch.cat([ck.float(), k], dim = 1)
                v = torch.cat([cv.float(), v], dim = 1)
        seq_len_q = q.shape[1]
        if segments is None:
            o = _attend(q, k, v, attention_mask)
        else:
            prefix_len = segments[-1][1] if segments else 0
            outs = []
            for start, end, is_text in segments:
                seg_mask = None
                if is_text:
                    seg_len = end - start
                    seg_mask = torch.cat(
                        [torch.ones(seg_len, start, dtype = torch.bool, device = q.device),
                         torch.tril(torch.ones(seg_len, seg_len, dtype = torch.bool, device = q.device))],
                        dim = 1)[None, None]
                if key_valid is not None:
                    kv_ok = key_valid[:, None, None, :end].bool()
                    seg_mask = kv_ok if seg_mask is None else (seg_mask & kv_ok)
                outs.append(_attend(q[:, start:end], k[:, :end], v[:, :end], seg_mask))
            outs.append(_attend(q[:, prefix_len:], k, v,
                                None if key_valid is None else key_valid[:, None, None, :].bool()))
            o = torch.cat(outs, dim = 1)
        o = o[:, :seq_len_q].flatten(2, 3).to(hidden_states.dtype)
        o = attn.to_out[0](o)
        return attn.to_out[1](o)


def install(transformer) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except Exception:  # noqa: BLE001
        pass
    n = 0
    for m in transformer.modules():
        if type(m).__name__ == "QwenImage21Attention":
            m.processor = RefProcessor()
            n += 1
    return n
