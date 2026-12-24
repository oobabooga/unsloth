import sys, torch, transformers
d, small = sys.argv[1], len(sys.argv) > 2
tok = transformers.AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM" if small else "unsloth/Qwen3-0.6B")
torch.manual_seed(0)
c = transformers.Qwen3MoeConfig(vocab_size = len(tok), hidden_size = 64 if small else 1024, intermediate_size = 128 if small else 2048,
    moe_intermediate_size = 64 if small else 768, num_hidden_layers = 2 if small else 8, num_attention_heads = 2 if small else 16,
    num_key_value_heads = 1 if small else 4, head_dim = 32 if small else 64, num_experts = 4 if small else 32, num_experts_per_tok = 2 if small else 4,
    decoder_sparse_step = 1, max_position_embeddings = 4096, tie_word_embeddings = False, eos_token_id = tok.eos_token_id)
m = transformers.Qwen3MoeForCausalLM(c).to(torch.bfloat16)
m.save_pretrained(d); tok.save_pretrained(d)
