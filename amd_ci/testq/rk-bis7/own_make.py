# own_make.py KIND DIR : a small DeepSeek V4.1 (13 layers) or NemoChonk (15 layers) with random weights, saved in the form FastModel loads
import os, sys; import unsloth; import torch; from unsloth.models import tp_native, pp_native; from tokenizers import Tokenizer, models, pre_tokenizers; import transformers as T
kind, out = sys.argv[1:3]; V = 8000; torch.manual_seed(0)
if kind == "nc":
    import _nemochonk_reference as R; from unsloth.models.nemochonk.convert import convert_checkpoint
    p = R.params(dim = 256, experts = 8, pattern = "M-M*EMEM*EMEM*E", idx_topk = 64, heads = 4); p["vocab_size"] = V; R.make(out + "_released", p); convert_checkpoint(out + "_released", out)
k = Tokenizer(models.WordLevel({"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, V)}}, unk_token = "<unk>")); k.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
k = T.PreTrainedTokenizerFast(tokenizer_object = k, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>", padding_side = "left", model_input_names = ["input_ids", "attention_mask"])
k.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}x9 {% endif %}"
if kind in ("ds", "mx"):
    try: import pytest
    except ImportError: import pytest_stub
    import test_parallel_deepseek_v41_gloo as D; from unsloth.models.deepseek_v41.modeling import build_compressed_token_map
    BIG = dict(hidden_size = 256, moe_intermediate_size = 64, num_hidden_layers = 12) if not os.environ.get("OWN_BIG") else dict(hidden_size = 2048, moe_intermediate_size = 1024, num_hidden_layers = 12, n_routed_experts = 32, num_experts_per_tok = 6)
    m, n = build_compressed_token_map(k); assert len(m) <= V, (len(m), V); ids = [2, 4, 6, 8, 10]
    x = D.build(lora = False, vocab_size = V, engram_compressed_vocab_size = n, **BIG, compress_ratios = [0, 0, 2, 2] + [1] * 8 + [0], kv_source_layer_ids = [2, 4], index_source_layer_ids = list(range(2, 12)), candidate_source_layer_id = 4, index_topk = 32, sliding_window = 64, **({"unsloth_experts_format": "mxfp4"} if kind == "mx" else {})); g = torch.Generator().manual_seed(3)
    for name, p in x.named_parameters():
        if p.dtype == torch.uint8: p.data.copy_(torch.randint(*((122, 127) if name.endswith("_scales") else (0, 256)), p.shape, dtype = torch.uint8, generator = g))
    if kind == "ds": x.save_pretrained(out)
    else:   # as it is: Unsloth's own save would write the packed experts as 16-bit
        from safetensors.torch import save_file; from unsloth.models.deepseek_v41 import modeling as MM; os.makedirs(out, exist_ok = True)
        x.config.unsloth_experts_format = "mxfp4"; x.config.architectures = ["DeepseekV41ForCausalLM"]; x.config.save_pretrained(out); sd = {**x.state_dict(), **MM._engram_table_entries(x)}; save_file({a: b.detach().clone().contiguous() for a, b in sd.items()}, out + "/model.safetensors", metadata = {"format": "pt"})
k.save_pretrained(out); print("MADE", kind, sorted(os.listdir(out))[:8], flush = True)
