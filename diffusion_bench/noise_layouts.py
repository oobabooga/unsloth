# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Shared initial noise across stacks: the canonical tensor and each stack's layout of it.

The canonical noise of a render is the baseline UI's own (bline/sample.py prepare_noise): a CPU generator seeded with
the request's seed, one float32 ``torch.randn`` over the baseline UI's latent shape for (family, width, height,
frames). Every other stack gets the SAME tensor, converted to the layout its pipeline draws its noise in (the shape
its ``randn_tensor`` call asks for), so a cross-stack LPIPS measures the stacks, not two noise draws.

Loaded by file path inside a stack's server process (shim/dbench_hooks.py; never put on a server's sys.path) and
imported by the harness (run_cell.py, parity.py, plan.py, selftest). Torch is imported lazily: the planner needs
none.

A family entry:
  canonical(width, height, frames) -> the baseline UI's latent shape (batch 1)
  stacks: {stack: layout name} for every stack whose noise draw is injectable, the layout's converters below
  impossible: {stack: "why (file:line)"} for a stack whose draw cannot be replaced by this tensor
  stage2: what each stack's second-stage noise is (two-stage pipelines), stated, not injected
A layout = (to_stack(canonical) -> stack tensor, from_stack(stack tensor) -> canonical, stack_shape(shape) -> shape).
"""

from __future__ import annotations

import hashlib
from typing import Optional

STACKS = ("blineui", "studio", "sglang", "vllm_omni", "diffusers")


# ---------------------------------------------------------------------------------------------- layouts
def _ident_shape(s):
    return list(s)


def _identity(t):
    return t


def _c5_to_f5(t):
    """[B, C, F, H, W] (the baseline UI's 5D latent) -> [B, F, C, H, W] (diffusers Qwen-Image's prepare_latents)."""
    return t.permute(0, 2, 1, 3, 4).contiguous()


def _f5_to_c5(t):
    return t.permute(0, 2, 1, 3, 4).contiguous()


def _c5_to_f5_shape(s):
    return [s[0], s[2], s[1], s[3], s[4]]


def _squeeze_f(t):
    """[B, C, 1, H, W] -> [B, C, H, W]: a 2D draw of a 1-frame 5D latent (same values, same order)."""
    return t.reshape(t.shape[0], t.shape[1], *t.shape[3:]).contiguous()


def _unsqueeze_f(t):
    return t.reshape(t.shape[0], t.shape[1], 1, *t.shape[2:]).contiguous()


def _squeeze_f_shape(s):
    return [s[0], s[1], *s[3:]]


def _pack2x2(t):
    """[B, C, H, W] -> [B, (H/2)(W/2), C*4], diffusers FLUX.1 / Qwen-Image _pack_latents order (c, ph, pw)."""
    b, c, h, w = t.shape
    return t.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


def _unpack2x2_to(shape):
    def f(t):
        b, c, h, w = shape
        return t.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w).contiguous()
    return f


def _tokens_nob(t):
    """[1, C, h, w] -> [h*w, C]: token-major rows, no batch (BFL FLUX.3 reference / SGLang / vLLM-Omni draw)."""
    return t[0].reshape(t.shape[1], -1).transpose(0, 1).contiguous()


def _from_tokens_nob(t, s):
    return t.transpose(0, 1).reshape(1, s[1], s[2], s[3]).contiguous()


def _unsqueeze1(t):
    """[B, C, h, w] -> [B, 1, C, h, w] (diffusers / SGLang / vLLM-Omni Qwen-Image prepare_latents)."""
    return t.unsqueeze(1).contiguous()


LAYOUTS: dict = {
    # name: (to_stack, from_stack(t, canonical_shape), stack_shape)
    "identity": (_identity, lambda t, s: t, _ident_shape),
    "c5_to_f5": (_c5_to_f5, lambda t, s: _f5_to_c5(t), _c5_to_f5_shape),
    "squeeze_f": (_squeeze_f, lambda t, s: _unsqueeze_f(t), _squeeze_f_shape),
    "tokens_nob": (_tokens_nob, _from_tokens_nob, lambda s: [s[2] * s[3], s[1]]),
    "unsqueeze1": (_unsqueeze1, lambda t, s: t.squeeze(1).contiguous(), lambda s: [s[0], 1, *s[1:]]),
    "pack2x2": (_pack2x2, lambda t, s: _unpack2x2_to(s)(t), lambda s: [s[0], (s[2] // 2) * (s[3] // 2), s[1] * 4]),
}


def to_stack(layout: str, t):
    return LAYOUTS[layout][0](t)


def from_stack(layout: str, t, canonical_shape):
    return LAYOUTS[layout][1](t, list(canonical_shape))


def stack_shape(layout: str, canonical_shape) -> list:
    return [int(x) for x in LAYOUTS[layout][2](list(canonical_shape))]


# ---------------------------------------------------------------------------------------------- families
def _flux2(w, h, f):  # EmptyFlux2LatentImage: [B, 128, H/16, W/16] (bline_extras/nodes_flux.py:57)
    return [1, 128, int(h) // 16, int(w) // 16]


FAMILIES: dict = {
    "flux.2-klein-4b": {
        "canonical": _flux2,
        "canonical_src": "BlineUI v0.46.0 bline_extras/nodes_flux.py:57 EmptyFlux2LatentImage zeros [B,128,H/16,W/16]; "
                         "bline/sample.py:9-11 prepare_noise_inner randn fp32 CPU over latent.size()",
        "stacks": {
            # the 128-channel patchified latent in every stack: the same tensor the transformer's x_embedder reads
            # (BlineUI bline/ldm/flux/model.py:341 rearrange b c h w -> b (h w) c with patch_size 1 == diffusers
            # _pack_latents reshape(B, C, H*W).permute(0, 2, 1)), so no conversion
            "blineui": "identity",
            "studio": "identity",       # diffusers pipeline_flux2_klein.py:496-503 randn_tensor((B, C*4, H/16, W/16))
            "diffusers": "identity",
            "sglang": "identity",       # configs/pipeline_configs/flux.py:568-575 prepare_latent_shape (B, 128, h/2, w/2);
                                        # stages/latent_preparation.py:172 randn_tensor(spec.shape)
            "vllm_omni": "identity",    # diffusion/models/flux2_klein/pipeline_flux2_klein.py:597-604 randn_tensor
        },
        "impossible": {},
    },
    "flux.3-klein": {
        "canonical": _flux2,  # bline_graphs/flux3_klein.py: EmptyFlux2LatentImage (B200 record [1,128,64,64])
        "canonical_src": "EmptyFlux2LatentImage, as FLUX.2; the Dec 2 B200 baseline-UI record's sha == canonical_noise",
        "stacks": {
            "blineui": "identity",
            # Studio draws the BFL reference noise itself: core/inference/diffusion_flux3.py:418-429 reference_noise
            # (seed, h, w) -> (1, 128, h, w) bf16, fed as latents= (:711, :754); the hook wraps that function
            "studio": "identity",
            # SGLang: stages/model_specific_stages/flux3_image.py:112-126 noise_tokens torch.randn((h*w, 128)) on a
            # CPU generator, rounded to bf16 in fp32 storage (the module's torch is proxied)
            "sglang": "tokens_nob",
            # vLLM-Omni: models/flux3/flux3_conditioning.py:22-40 sample_image_latents torch.randn((h*w, 128)) on a
            # CPU generator, then .to(dtype).unsqueeze(0) (the module's torch is proxied)
            "vllm_omni": "tokens_nob",
        },
        "impossible": {},
    },
    "moss-image-sft": {
        "canonical": _flux2,  # bline_graphs/moss_image.py: EmptyFlux2LatentImage
        "canonical_src": "EmptyFlux2LatentImage zeros [B,128,H/16,W/16]",
        # Studio core/inference/diffusion_moss_image.py bline_noise draws the baseline UI's CPU noise itself (wrapped)
        "stacks": {"blineui": "identity", "studio": "identity"},
        "impossible": {},
    },
    "wan2.2-5b": {
        # Wan22ImageToVideoLatent: [1,48,(F-1)/4+1,H/16,W/16]; diffusers WanPipeline.prepare_latents randn_tensor: same
        "canonical": lambda w, h, f: [1, 48, (int(f or 121) - 1) // 4 + 1, int(h) // 16, int(w) // 16],
        "canonical_src": "bline_extras/nodes_wan.py Wan22ImageToVideoLatent; bline/latent_formats.py Wan22 (48 ch, /16)",
        "stacks": {"blineui": "identity", "studio": "identity", "diffusers": "identity"},
        "impossible": {},
    },
    "krea-2": {
        # EmptyLatentImage [1,4,H/8,W/8] -> bline/sample.py fix_empty_latent_channels: 16 channels, unsqueeze(2)
        # (Krea2 latent_dimensions 3): the B200 baseline-UI record draws [1,16,1,128,128] at 1024^2
        "canonical": lambda w, h, f: [1, 16, 1, int(h) // 8, int(w) // 8],
        "canonical_src": "bline/sample.py:45-64 fix_empty_latent_channels; B200 record sha == canonical_noise",
        "stacks": {
            "blineui": "identity",
            "studio": "squeeze_f",      # diffusers Krea2 prepare_latents randn_tensor [1,16,H/8,W/8] (B200 record)
            "diffusers": "squeeze_f",
            "vllm_omni": "squeeze_f",   # models/krea2/pipeline_krea2.py:325-339 randn_tensor((B, C, H/8, W/8))
            # stages/model_specific_stages/krea2.py:121-133 torch.randn(1, C, H/8, W/8, generator=<device gen>)
            # per row (module torch proxied), then rearrange 2x2 patches as the baseline UI's model does
            "sglang": "squeeze_f",
        },
        "impossible": {},
    },
    "qwen-image-2.1": {
        # EmptyLatentImage -> fix_empty_latent_channels: 64 channels at /16 (B200 record [1,64,64,64] at 1024^2)
        "canonical": lambda w, h, f: [1, 64, int(h) // 16, int(w) // 16],
        "canonical_src": "bline/sample.py:45-64 fix_empty_latent_channels; B200 record sha == canonical_noise",
        "stacks": {
            "blineui": "identity",
            "studio": "unsqueeze1",     # diffusers QwenImage 2.1 prepare_latents randn_tensor (1,1,64,h,w) (B200 record)
            "diffusers": "unsqueeze1",
            "vllm_omni": "unsqueeze1",  # models/qwen_image_21/pipeline_qwen_image_21.py:890-892 (B,1,C,H/16,W/16)
            # configs/pipeline_configs/qwen_image21.py:72-79 prepare_latent_shape (B,1,C,H/16,W/16) ->
            # stages/latent_preparation.py:172 randn_tensor; packed by reshape(B,C,-1).transpose(1,2) (:81-84)
            "sglang": "unsqueeze1",
        },
        "impossible": {},
    },
    "minimax-h3": {
        "canonical": None,
        "impossible": {
            "*": "not wired: the joint video+audio draw has no one canonical tensor across stacks. Studio "
                 "core/inference/video_minimax_h3_sampling.py:257-264 h3_reference_noise draws video [1,24,T,H,W] "
                 "THEN audio [1,32,2,T] from ONE CPU generator; vLLM-Omni models/minimax_h3/pipeline_minimax_h3.py:"
                 "1935-1960 _initial_noise re-seeds a second generator for the audio rows; the baseline UI's guider "
                 "sees only the video latent [1,24,T,H,W] (B200 record), its audio noise path is a separate "
                 "latent. A shared video tensor with stack-own audio noise is not the same initial state",
        },
    },
    "minimax-h3-image": {
        "canonical": None,
        "impossible": {
            "*": "not wired: the baseline UI's sampler latent is the conditioning node's output (bline_graphs/"
                 "minimax_h3_image.py:46 latent_image [\"cond\", 1]) and its guider noise event carries no tensor "
                 "sha on the B200 record (nested latent); Studio core/inference/diffusion_minimax_h3_image.py:1064 "
                 "and vLLM-Omni models/minimax_h3/pipeline_minimax_h3_image.py:620-630 _noise_rows draw patch rows "
                 "[1,C,1,h,w] from their own generators; the canonical layout of the baseline UI's draw is unproven",
        },
    },
    "ltx-2.5": {
        "canonical": None,
        "impossible": {
            "*": "not wired: two stages with two draws. Stage 1 on the baseline UI is a NestedTensor (video "
                 "[1,128,F,h,w] + audio) packed by bline/samplers.py:1281-1284 (the hook skips nested noise); stage 2 "
                 "draws again with the SAME seed over the 2x upscaled latent (bline_graphs/ltx25.py:78-79 noise1 / "
                 "noise2, ManualSigmas 0.85..0). Studio draws the stage-1 video latent through randn_tensor "
                 "([1,128,F,h,w] fp32 on the B200 record: identity layout, injectable) but its audio latent and "
                 "stage-2 re-noise are separate draws; vLLM-Omni models/ltx2/ltx2_runtime.py:714 re-noises stage 2 "
                 "with randn_tensor(latents.shape) on the request generator; SGLang stages/model_specific_stages/"
                 "ltx_2/latent_preparation_av.py:140 draws the audio latent separately. Stage-2 noise therefore "
                 "differs on every stack (each its own generator, the baseline UI its seed over the upscaled latent)",
        },
    },
}
ALIASES = {"flux2-klein-4b": "flux.2-klein-4b", "flux.2-klein": "flux.2-klein-4b", "flux2-klein": "flux.2-klein-4b",
           "flux3-klein": "flux.3-klein", "flux.3": "flux.3-klein", "krea2": "krea-2",
           "qwen-image-21": "qwen-image-2.1", "minimax-h3-video": "minimax-h3", "ltx25": "ltx-2.5"}


def family_key(family: Optional[str]) -> Optional[str]:
    if not family:
        return None
    f = str(family).strip().lower()
    f = ALIASES.get(f, f)
    return f if f in FAMILIES else None


def canonical_shape(family: str, width: int, height: int, frames: Optional[int] = None) -> Optional[list]:
    fam = family_key(family)
    if fam is None or not FAMILIES[fam].get("canonical"):
        return None
    return [int(x) for x in FAMILIES[fam]["canonical"](int(width), int(height), frames)]


def layout_for(family: str, stack: str) -> tuple:
    """(layout name, None) when the stack's draw is injectable, else (None, reason)."""
    fam = family_key(family)
    if fam is None:
        return None, f"no shared-noise layout for family {family!r} (noise_layouts.FAMILIES)"
    ent = FAMILIES[fam]
    if stack in (ent.get("stacks") or {}):
        return ent["stacks"][stack], None
    why = (ent.get("impossible") or {}).get(stack) or (ent.get("impossible") or {}).get("*")
    return None, why or f"stack {stack!r} has no layout for {fam} (noise_layouts.FAMILIES)"


def coverage() -> dict:
    """{family: {stack: "inject:<layout>" | "impossible: why"}} for the report / README."""
    out = {}
    for fam, ent in FAMILIES.items():
        row = {s: f"inject:{lay}" for s, lay in (ent.get("stacks") or {}).items()}
        row.update({s: f"impossible: {why}" for s, why in (ent.get("impossible") or {}).items()})
        if ent.get("stage2"):
            row["stage2"] = ent["stage2"]
        out[fam] = row
    return out


# ---------------------------------------------------------------------------------------------- tensors
def canonical_noise(seed: int, shape):
    """The baseline UI's noise for one batch-1 render: bline/sample.py prepare_noise = torch.manual_seed(seed) (the
    default CPU generator) then torch.randn(shape, float32, cpu). A private CPU generator seeded the same way draws
    the same stream without touching the process's global RNG."""
    import torch

    g = torch.Generator(device = "cpu")
    g.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return torch.randn([int(x) for x in shape], dtype = torch.float32, generator = g, device = "cpu")


def sha16(t) -> Optional[str]:
    """sha256[:16] over the tensor's fp32 CPU contiguous bytes (the parity hooks' noise sha)."""
    try:
        import torch

        arr = t.detach().to("cpu", dtype = torch.float32).contiguous().numpy()
        return hashlib.sha256(arr.tobytes()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return None


def store_name(family: str, seed: int, shape) -> str:
    return f"{family_key(family) or family}__s{int(seed)}__{'x'.join(str(int(x)) for x in shape)}.npy"


def prepare(family: str, stack: str, seed: int, width: int, height: int, frames: Optional[int] = None) -> dict:
    """Everything one injection needs: {canonical, canonical_sha, layout, stack_tensor (fp32), stack_shape,
    roundtrip_sha} or {error}. roundtrip_sha = sha(from_stack(to_stack(canonical))): equal to canonical_sha proves
    the layout conversion is a pure re-arrangement of the same values."""
    shape = canonical_shape(family, width, height, frames)
    layout, why = layout_for(family, stack)
    if shape is None or layout is None:
        return {"error": why or f"no canonical shape for {family!r}"}
    can = canonical_noise(seed, shape)
    st = to_stack(layout, can)
    return {"canonical": can, "canonical_shape": shape, "canonical_sha": sha16(can), "layout": layout,
            "stack_tensor": st, "stack_shape": list(st.shape),
            "roundtrip_sha": sha16(from_stack(layout, st, shape))}

