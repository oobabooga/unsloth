import json, os, shutil, sys, torch, transformers
src, out = sys.argv[1:3]
c = json.load(open(src + "/config.json")); t = c["text_config"]
t.update(hidden_size = 64, num_hidden_layers = 4, layer_types = ["linear_attention"] * 3 + ["full_attention"], num_attention_heads = 4, num_key_value_heads = 1, head_dim = 32,
  hc_lowrank = 8, heads_per_ngram = 8, indexer_head_dim = 16, indexer_n_heads = 2, linear_key_head_dim = 8, linear_num_key_heads = 2, linear_num_value_heads = 4, linear_value_head_dim = 16,
  make_ngram_vocab_size_divisible_by = 64, moe_intermediate_size = 32, shared_expert_intermediate_size = 32, ngram_vocab_size_base = 1000, num_experts = 4, num_experts_per_tok = 2, ple_embed_dim = 64, split_ngram_parts = 4, max_position_embeddings = 8192)
t["rope_parameters"]["mrope_section"] = [2, 1, 1]
c["vision_config"].update(out_hidden_size = 64)  # the tower stays as large and deep as in the release
os.makedirs(out, exist_ok = True); json.dump(c, open(out + "/config.json", "w"))
cfg = transformers.AutoConfig.from_pretrained(out); torch.manual_seed(0)
m = transformers.AutoModelForImageTextToText.from_config(cfg, dtype = torch.float32).to(torch.bfloat16)
m.save_pretrained(out); print("MADE", type(m).__name__, sum(p.numel() for p in m.parameters()) / 1e6, "M", [n for n, _ in m.named_children()])
for f in os.listdir(src):
    if f.startswith((".", "config.json")): continue
    (shutil.copytree if os.path.isdir(f"{src}/{f}") else shutil.copy)(f"{src}/{f}", f"{out}/{f}", **({"dirs_exist_ok": True} if os.path.isdir(f"{src}/{f}") else {}))
