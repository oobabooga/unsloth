"""A Qwen3-MoE GGUF with random blocks, attention and experts quantized, layer sizes chosen by the caller."""
import json
import numpy as np
import torch
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

# f16 scale fields of a block, and a scale that gives weights of about 0.03
FIELDS = {"Q4_K": ((0, 2), 1e-4), "Q5_K": ((0, 2), 5e-5), "Q6_K": ((208,), 3e-5), "Q8_0": ((0,), 5e-4)}


def blocks(rng, name, *shape):
    t = ref.GGML_TYPE_IDS[name]; elems, size = ref.GGML_BLOCK[t]
    raw = rng.integers(0, 256, size = (int(np.prod(shape)) // elems, size), dtype = np.uint8)
    where, scale = FIELDS[name]
    for at in where: raw[:, at : at + 2] = np.array([scale], dtype = np.float16).view(np.uint8)
    return raw.reshape(*shape[:-1], ref.row_bytes(t, shape[-1]))


def write(path, hidden, ffn, experts, layers, heads, kv, vocab, plan):
    import gguf
    w, rng, head = gguf.GGUFWriter(str(path), "qwen3moe"), np.random.default_rng(0), 128
    for k, v in {"context_length": 8192, "embedding_length": hidden, "block_count": layers, "feed_forward_length": 2 * hidden, "attention.head_count": heads,
                 "attention.head_count_kv": kv, "attention.key_length": head, "attention.value_length": head, "expert_count": experts, "expert_used_count": 8 if experts >= 8 else 2,
                 "expert_feed_forward_length": ffn}.items(): w.add_uint32(f"qwen3moe.{k}", v)
    w.add_float32("qwen3moe.rope.freq_base", 1e6); w.add_float32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_string("tokenizer.ggml.model", "gpt2"); w.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)])
    f32 = lambda *s: (rng.standard_normal(s) * 0.03).astype(np.float32)
    one = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    def q(name, kind, *shape): w.add_tensor(name, blocks(rng, kind, *shape), raw_dtype = gguf.GGMLQuantizationType(ref.GGML_TYPE_IDS[kind]))
    w.add_tensor("token_embd.weight", f32(vocab, hidden)); w.add_tensor("output.weight", f32(vocab, hidden)); w.add_tensor("output_norm.weight", one(hidden))
    for i in range(layers):
        p, (gate_up, down, attn) = f"blk.{i}.", plan[i % len(plan)]
        q(p + "attn_q.weight", attn, heads * head, hidden); q(p + "attn_k.weight", attn, kv * head, hidden); q(p + "attn_v.weight", attn, kv * head, hidden)
        q(p + "attn_output.weight", attn, hidden, heads * head)
        w.add_tensor(p + "attn_q_norm.weight", one(head)); w.add_tensor(p + "attn_k_norm.weight", one(head))
        w.add_tensor(p + "attn_norm.weight", one(hidden)); w.add_tensor(p + "ffn_norm.weight", one(hidden)); w.add_tensor(p + "ffn_gate_inp.weight", f32(experts, hidden))
        q(p + "ffn_gate_exps.weight", gate_up, experts, ffn, hidden); q(p + "ffn_up_exps.weight", gate_up, experts, ffn, hidden); q(p + "ffn_down_exps.weight", down, experts, hidden, ffn)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def load(folder, dtype, **size):
    from transformers import AutoModelForCausalLM
    write(folder / "m.gguf", **size)
    with gp.gguf_packed_load(str(folder / "m.gguf")):
        m = AutoModelForCausalLM.from_pretrained(folder, gguf_file = "m.gguf", dtype = dtype, attn_implementation = "sdpa", quantization_config = gp.gguf_packed_quantization_config())
    (folder / "m.gguf").unlink()
    return m
