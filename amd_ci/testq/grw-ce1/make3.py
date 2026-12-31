# make3.py CONFIG_DIR OUT LAYERS [quant] [tiny] : the first LAYERS layers of a model from its config.json with random 16-bit weights at the real sizes (vision parts one layer deep); quant: Linear layers in NF4 as in our bnb-4bit uploads
import json, os, sys, torch
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); quant, tiny = "quant" in sys.argv, "tiny" in sys.argv; os.makedirs(out, exist_ok = True)
from transformers import AutoConfig, PreTrainedTokenizerFast; import transformers, tokenizers
from safetensors.torch import save_file
c = json.load(open(f"{src}/config.json")); q = c.pop("quantization_config", None); t = c.get("text_config", c); depth = t["num_hidden_layers"]
for k, v in list(t.items()):
    if isinstance(v, list) and len(v) == depth: t[k] = v[:n]
t["num_hidden_layers"] = n; t.update(num_kv_shared_layers = min(4, t["num_kv_shared_layers"])) if t.get("num_kv_shared_layers") else None; t["bos_token_id"], t["eos_token_id"], t["pad_token_id"] = 0, 1, 2; c["pad_token_id"] = 2
for k in ("vision_config", "audio_config"):
    if isinstance(c.get(k), dict):
        for a in ("num_hidden_layers", "depth", "num_layers"):
            if a in c[k]:
                for x, v in list(c[k].items()):
                    if isinstance(v, list) and len(v) == c[k][a] > 1: c[k][x] = v[:1]
                c[k][a] = 1
if tiny:
    f = dict(hidden_size = 256, intermediate_size = 512, moe_intermediate_size = 128, num_experts = 8, num_attention_heads = 4, head_dim = 32, global_head_dim = 64, vocab_size = 32000, vocab_size_per_layer_input = 32000, num_key_value_heads = 2, top_k_experts = 4); t.update({k: v for k, v in f.items() if k in t})
json.dump(c, open(f"{out}/config.json", "w")); config = AutoConfig.from_pretrained(out); cls = getattr(transformers, c["architectures"][0])
with torch.device("meta"): m = cls(config)
real = {k: b for k, b in m.named_buffers()}; tied = getattr(m, "all_tied_weights_keys", None) or getattr(m, "_tied_weights_keys", None) or {}
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); index, shard, k, size, done = {}, {}, 0, 0, 0
def flush():
    global shard, k, size
    if shard: k += 1; name = f"model-{k:05d}.safetensors"; save_file(shard, f"{out}/{name}", metadata = {"format": "pt"}); index.update({x: name for x in shard}); shard, size = {}, 0
def put(name, x):
    global size, done
    x = x.contiguous().cpu(); shard[name] = x; size += x.numel() * x.element_size(); done += x.numel() * x.element_size()
    if size > 2 * 2**30: flush()
if quant:
    import bitsandbytes as bnb; skip = q["llm_int8_skip_modules"]; linear = {a + ".weight" for a, x in m.named_modules() if isinstance(x, torch.nn.Linear) and not any(s in a for s in skip)}; packed = {}
for a, p in m.state_dict().items():
    if t.get("tie_word_embeddings") and (a in tied or a == "lm_head.weight"): continue
    if a in real:
        if a.endswith(("scale", "scalar", "std", "bias", "min", "max")) or "std_" in a: put(a, torch.ones(p.shape, dtype = p.dtype))
        continue
    if quant and a in linear:
        if p.shape not in packed: packed[p.shape] = bnb.functional.quantize_4bit(torch.randn(p.shape, device = dev) * 0.02, quant_type = "nf4", compress_statistics = True, blocksize = 64)
        w, s = packed[p.shape]; put(a, w.clone()); [put(f"{a}.{x}", y.clone()) for x, y in s.as_dict(packed = True).items()]
    elif p.dim() < 2: put(a, torch.ones(p.shape, dtype = torch.bfloat16) if "bias" not in a else torch.zeros(p.shape, dtype = torch.bfloat16))
    else: put(a, torch.randn(p.shape, device = dev, dtype = torch.bfloat16).mul_(0.02))
flush(); json.dump(dict(metadata = {}, weight_map = index), open(f"{out}/model.safetensors.index.json", "w"))
if quant: c["quantization_config"] = q
json.dump(c, open(f"{out}/config.json", "w"))
v = min(32000, t["vocab_size"]); tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<bos>": 0, "<eos>": 1, "<pad>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, v)}}, unk_token = "<unk>")); tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tk = PreTrainedTokenizerFast(tokenizer_object = tk, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>", model_input_names = ["input_ids", "attention_mask"])
tk.chat_template = "{% for m in messages %}{{ m['content'] }} {{ eos_token }}{% endfor %}"; tk.save_pretrained(out); print("MADE", len(index), "tensors", k, "files", round(done / 2**30, 2), "GiB")
