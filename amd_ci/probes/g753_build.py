"""Build a 2-layer real-width Qwen3-30B-A3B random copy (bf16) into argv[1]."""
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen3_moe import Qwen3MoeConfig

out = sys.argv[1]
cfg = Qwen3MoeConfig(vocab_size=151936, hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768,
                     num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=4, head_dim=128,
                     num_experts=128, num_experts_per_tok=8, norm_topk_prob=True, max_position_embeddings=40960,
                     rope_theta=1000000.0, rms_norm_eps=1e-6, tie_word_embeddings=False, decoder_sparse_step=1,
                     mlp_only_layers=[], bos_token_id=151643, eos_token_id=151645)
torch.manual_seed(0)
with torch.device("cuda"):
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
m.save_pretrained(out)
tok = None
for repo in ("Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-0.6B"):
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        break
    except Exception as e:  # noqa: BLE001
        print("tokenizer", repo, "failed", repr(e)[:300])
tok.save_pretrained(out)
print("BUILT", sum(p.numel() for p in m.parameters()))
