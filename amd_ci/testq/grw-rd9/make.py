# make.py DIR [gemma] [small] : Qwen4-35B-A3B (or Gemma 4 26B-A4B) at its real sizes with random weights: experts in NF4 with double quantization, the rest in bf16. Nothing is downloaded.
import json, os, sys, torch
out, small, gemma, q3, b16 = sys.argv[1], "small" in sys.argv, "gemma" in sys.argv, "q3" in sys.argv, "b16" in sys.argv; dense = False; os.makedirs(out, exist_ok = True)
from transformers import BitsAndBytesConfig, Gemma4Config, Gemma4ForConditionalGeneration, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
if not q3: from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from safetensors.torch import save_file; import tokenizers
cfg = dict(attention_bias = False, attention_dropout = 0.0, hc_count = 4, hc_lowrank = 256, head_dim = 256, heads_per_ngram = 8, hidden_act = "silu", hidden_size = 2048, indexer_budget = 2048, indexer_compress_ratio = 4, indexer_head_dim = 128, indexer_kv_heads = 1, indexer_n_heads = 4,
    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 10, linear_conv_kernel_dim = 4, linear_key_head_dim = 128, linear_num_key_heads = 16, linear_num_value_heads = 32, linear_value_head_dim = 128, make_ngram_vocab_size_divisible_by = 512, max_position_embeddings = 4096, moe_intermediate_size = 512,
    ngram_size = 3, ngram_vocab_size_base = 9973, num_attention_heads = 16, num_experts = 256, num_experts_per_tok = 8, num_hidden_layers = 40, num_key_value_heads = 2, output_gate_type = "sigmoid", ple_conv_kernel_size = 4, ple_embed_dim = 2048, ple_layer_ids = [2], rms_norm_eps = 1e-6,
    rope_parameters = dict(partial_rotary_factor = 0.25, rope_theta = 10000000, rope_type = "default"), shared_expert_intermediate_size = 512, split_ngram_parts = 128, tie_word_embeddings = False, vocab_size = 32000 if small or os.environ.get('VOCAB') else 248320, bos_token_id = 0, eos_token_id = 1, pad_token_id = 2)
tiny = dict(hidden_size = 256, num_experts = 8, moe_intermediate_size = 64, num_hidden_layers = 8, layer_types = cfg["layer_types"][:8], head_dim = 32, num_attention_heads = 8, hc_lowrank = 32, ple_embed_dim = 256, linear_num_key_heads = 4, linear_num_value_heads = 8, linear_key_head_dim = 32, linear_value_head_dim = 32)
if small: cfg.update(tiny)
if os.environ.get('EXPERTS') and not small: cfg.update(num_experts = int(os.environ['EXPERTS']))
if os.environ.get('LAYERS') and not small: n = int(os.environ['LAYERS']); cfg.update(num_hidden_layers = n, layer_types = cfg['layer_types'][:n])
ints = {} if gemma or q3 else {n: b for n, b in Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**{**cfg, **tiny})).state_dict().items() if not b.is_floating_point()}  # tables that depend on the n-gram settings only
cfg['ple_layer_ids'] = [min(2, cfg['num_hidden_layers'])]; config = None if q3 else Qwen4MoeTextConfig(**cfg)
if gemma:   # the real config beside this file
    c = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemma4_26b.json"))); t, v = c["text_config"], c["vision_config"]; t["max_position_embeddings"] = 4096
    if small:
        t.update(num_hidden_layers = 6, layer_types = t["layer_types"][:6], num_experts = 8, vocab_size = 32000, hidden_size = 256, head_dim = 32, global_head_dim = 64, intermediate_size = 256, moe_intermediate_size = 64); v.update(num_hidden_layers = 1)
        c.update(audio_token_id = 31001, boa_token_id = 31002, boi_token_id = 31003, eoa_token_id = 31004, eoa_token_index = 31004, eoi_token_id = 31005, image_token_id = 31006, video_token_id = 31007)
    if os.environ.get("LAYERS") and not small: n = int(os.environ["LAYERS"]); t.update(num_hidden_layers = n, layer_types = t["layer_types"][:n]); v.update(num_hidden_layers = 1); t.pop("per_layer_config", None)
    t.update(eos_token_id = 1, bos_token_id = 2, pad_token_id = 0); c.update(eos_token_id = 1, pad_token_id = 0)
    config = Gemma4Config(**{k: x for k, x in c.items() if k not in ("architectures", "model_type", "transformers_version", "torch_dtype")})
if False: n = int(os.environ["LAYERS"]); config.text_config.num_hidden_layers = n; config.text_config.layer_types = config.text_config.layer_types[:n]; config.vision_config.num_hidden_layers = 1
if q3:   # Qwen3-30B-A3B
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    config = Qwen3MoeConfig(**({**(dict(hidden_size = 256, head_dim = 32, num_attention_heads = 8, num_key_value_heads = 4, moe_intermediate_size = 64, num_experts = 8, num_hidden_layers = 2) if small else dict(hidden_size = 2048, head_dim = 128, num_attention_heads = 32, num_key_value_heads = 4, moe_intermediate_size = 768, num_experts = 128, num_hidden_layers = int(os.environ.get("LAYERS", 2)))), **json.loads(os.environ.get("Q3", "{}"))}), num_experts_per_tok = int(os.environ.get("TOPK", 8)), decoder_sparse_step = 1, mlp_only_layers = [], norm_topk_prob = True, rms_norm_eps = 1e-6, max_position_embeddings = 4096, vocab_size = 32000, bos_token_id = 0, eos_token_id = 1, pad_token_id = 2, tie_word_embeddings = False)
with torch.device("meta"): m = (Qwen3MoeForCausalLM if q3 else Gemma4ForConditionalGeneration if gemma else Qwen4MoeForCausalLM)(config)
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); index, shard, k, size, packed = {}, {}, 0, 0, {}
try: import bitsandbytes as bnb
except ImportError: import unsloth; import bitsandbytes as bnb   # its stand-in
def flush():
    global shard, k, size
    if shard: k += 1; name = f"model-{k:05d}.safetensors"; save_file(shard, f"{out}/{name}", metadata = {"format": "pt"}); index.update({n: name for n in shard}); shard, size = {}, 0
def put(n, t):
    global size
    t = t.contiguous().cpu(); shard[n] = t; size += t.numel() * t.element_size()
    if size > 2 * 2**30: flush()
buffers = dict(m.named_buffers())
nf4 = lambda n: gemma and "language_model.layers." in n and n.endswith("_proj.weight") and (".self_attn." in n or ".mlp." in n)
SKEW = float(os.environ.get("ROUTE_SKEW", "0.55"))   # uneven experts: with 0.55 the expert cache hits as often as on real Qwen4 routes (calib.py)
seen = set()
for n, p in m.state_dict().items():
    if n.startswith("lm_head") and gemma: continue   # tied
    if (n.endswith((".experts.gate_up_proj", ".experts.down_proj")) or nf4(n)) and not b16:
        if p.shape not in packed: packed[p.shape] = bnb.functional.quantize_4bit(torch.randn(p.shape, device = dev, dtype = torch.float32) * 0.02, quant_type = "nf4", compress_statistics = True, blocksize = 64)
        w, q = packed[p.shape]; put(n, w.clone())
        for a, b in q.as_dict(packed = True).items(): put(f"{n}.{a}", b.clone())
    elif n in ints: put(n, ints[n].clone())
    elif n in buffers and gemma: put(n, (torch.zeros if "bias" in n else torch.ones)(p.shape, dtype = torch.bfloat16))
    elif n in buffers: print("LEFT OUT", n, p.dtype, tuple(p.shape))
    elif n.endswith((".mlp.gate.weight", ".router.proj.weight")): put(n, (torch.randn(p.shape, device = dev) * torch.exp(SKEW * torch.randn(p.shape[0], 1, device = dev)) * (1.0 if gemma else 0.02)).bfloat16())
    elif p.dim() == 1: put(n, torch.ones(p.shape, dtype = torch.bfloat16) if "norm" in n or "scale" in n else torch.zeros(p.shape, dtype = torch.bfloat16))
    else: put(n, (torch.randn(p.shape, device = dev) * 0.02).bfloat16())
flush(); json.dump(dict(metadata = {}, weight_map = index), open(f"{out}/model.safetensors.index.json", "w"))
config.quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_compute_dtype = torch.bfloat16, bnb_4bit_quant_type = "nf4", bnb_4bit_use_double_quant = True, llm_int8_skip_modules = [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and not nf4(n + ".weight")] if "long" in sys.argv else ["lm_head", "shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj", "shared_expert_gate", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight", "out_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj", "key_proj", "value_proj"] if not gemma else ["lm_head", "embed_tokens", "model.vision_tower", "model.embed_vision", "router.proj"]).to_dict()
from transformers.quantizers.quantizers_utils import should_convert_module as _s; L = config.quantization_config["llm_int8_skip_modules"]
if q3: config.quantization_config["llm_int8_skip_modules"] = L = ["lm_head", "q_proj", "k_proj", "v_proj", "o_proj", "gate"]
wrong = [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and _s(n, L) != nf4(n + ".weight")]; assert not wrong, wrong[:5]; print("SKIP LIST", len(L))
json.dump([n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and not nf4(n + ".weight")], open(f"{out}/skip_long.json", "w"))
if b16: del config.quantization_config
config.architectures = [type(m).__name__]; config.dtype = torch.bfloat16; config.save_pretrained(out)
V = 31000 if small or os.environ.get('VOCAB') else (262000 if gemma else 248000); special = {"<pad>": 0, "<eos>": 1, "<bos>": 2} if gemma else {"<bos>": 0, "<eos>": 1, "<pad>": 2}
tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({**special, "<unk>": 3, **{f"x{i}": i for i in range(4, V)}}, unk_token = "<unk>")); tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tk = PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>", padding_side = "left", model_input_names = ["input_ids", "attention_mask"])
tk.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}x9 {% endif %}"; tk.save_pretrained(out)
print("MADE", len(index), "tensors", k, "files", round(sum(os.path.getsize(f"{out}/{f}") for f in os.listdir(out)) / 2**30, 2), "GiB", flush = True)
