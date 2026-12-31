# mk.py TYPE DIR : a small random mixture-of-experts model of this family, 4 layers, 8 experts, 16 bit
import json, os, sys, torch, transformers, tokenizers; from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast
mt, d = sys.argv[1:3]; small = dict(hidden_size = 256, intermediate_size = 256, moe_intermediate_size = 128, shared_expert_intermediate_size = 128, num_hidden_layers = 4, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, num_experts = 8, n_routed_experts = 8, num_local_experts = 8, num_experts_per_tok = 2, num_experts_per_token = 2, moe_num_experts = 8, moe_topk = 2, moe_k = 2, n_shared_experts = 1, first_k_dense_replace = 0, moe_layer_start_index = 0, moe_num_shared_experts = 1, decoder_sparse_step = 1, mlp_only_layers = [], vocab_size = 1024, max_position_embeddings = 2048, bos_token_id = 0, eos_token_id = 1, pad_token_id = 2, moe_hidden_size = 256, tie_word_embeddings = False, num_nextn_predict_layers = 0, n_group = 1, topk_group = 1, linear_num_key_heads = 4, linear_num_value_heads = 4, linear_key_head_dim = 32, linear_value_head_dim = 32, q_lora_rank = 32, kv_lora_rank = 32, qk_rope_head_dim = 32, v_head_dim = 32, qk_nope_head_dim = 32, qk_head_dim = 64)
cls = type(AutoConfig.for_model(mt)); c0 = cls(); text = c0.get_text_config(); T = type(text); keep = {k: v for k, v in small.items() if hasattr(text, k)}
lt = getattr(text, "layer_types", None); extra = {}
if lt: kinds = list(dict.fromkeys(lt)); extra["layer_types"] = [kinds[i % len(kinds)] for i in range(4)] if mt not in ("mixtral",) else lt[:4]
def build(k): return T(**k)
k = {**keep, **extra}
try: c = build(k)
except Exception as e: print("first try", type(e).__name__, str(e)[:200]); k.pop("layer_types", None); c = build(k)
if hasattr(c, "rope_scaling") and False: c.rope_scaling = None
torch.manual_seed(0)
try: m = AutoModelForCausalLM.from_config(c, dtype = torch.bfloat16)
except ValueError:   # only a class with a vision part: keep that part small too
    c = cls(text_config = c.to_dict()); m = transformers.AutoModelForImageTextToText.from_config(c, dtype = torch.bfloat16)
for n, p in m.named_parameters(): p.data.normal_(0, 0.02) if p.dim() > 1 else None
m.save_pretrained(d); tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, 1024)}}, unk_token = "<unk>")); tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tk = PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>"); tk.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"; tk.save_pretrained(d)
e = next((x for n, x in m.named_modules() if n.endswith("experts")), None); x = torch.arange(8, 40)[None]; print("MADE", mt, type(m).__name__, "experts", type(e).__name__, [(n, tuple(p.shape)) for n, p in e.named_parameters()][:2] if e is not None else None, "loss", round(m.float()(x, labels = x).loss.item(), 3), flush = True)
