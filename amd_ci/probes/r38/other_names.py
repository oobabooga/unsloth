"""The same LoRA with diffusers' layer names, written without any Studio code."""
from safetensors.torch import load_file, save_file
D = 3072
LEAF = {"img_attn.qkv": ("attn.to_q", "attn.to_k", "attn.to_v"), "txt_attn.qkv": ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"), "img_attn.proj": ("attn.to_out.0",), "txt_attn.proj": ("attn.to_add_out",),
    "img_mlp.0": ("ff.net.0.proj",), "img_mlp.2": ("ff.net.2",), "txt_mlp.0": ("ff_context.net.0.proj",), "txt_mlp.2": ("ff_context.net.2",), "linear1": ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"), "linear2": ("proj_out",)}


def write(src, dst):
    state, new = load_file(str(src)), {}
    for key in [k for k in state if k.endswith(".lora_A.weight")]:
        stem = key[: -len(".lora_A.weight")]; kind, n, leaf = stem.removeprefix("diffusion_model.").split(".", 2); a, b = state.pop(key), state.pop(stem + ".lora_B.weight")
        to = LEAF[leaf]; rows = [D, D, D, 4 * D] if leaf == "linear1" else [b.shape[0] // len(to)] * len(to); block = {"double_blocks": "transformer_blocks", "single_blocks": "single_transformer_blocks"}[kind]
        for name, up in zip(to, b.split(rows)): new[f"transformer.{block}.{n}.{name}.lora_A.weight"], new[f"transformer.{block}.{n}.{name}.lora_B.weight"] = a.clone(), up.contiguous().clone()
    assert not state, list(state)[:5]
    save_file(new, str(dst)); return len(new) // 2
