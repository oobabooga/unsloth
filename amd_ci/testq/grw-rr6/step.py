# step.py ARCH DTYPE TAG : LoRA training of a random model of real width: gradient of a fixed batch (saved), then the time of a step
import os, sys, json, time, statistics, tempfile, torch
arch, dtype, tag, d = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; import unsloth; from unsloth import FastModel
import transformers as T, tokenizers
mk = f"{d}/{arch}"
if not os.path.exists(mk + "/config.json"):
    torch.manual_seed(0); b = dict(vocab_size = 32000, max_position_embeddings = 4096, pad_token_id = 0, eos_token_id = 1, bos_token_id = 2, tie_word_embeddings = False)
    if arch == "llama": c = T.LlamaConfig(hidden_size = 2048, intermediate_size = 8192, num_hidden_layers = 6, num_attention_heads = 16, num_key_value_heads = 8, **b)
    elif arch == "qwen3": c = T.Qwen3Config(hidden_size = 2048, intermediate_size = 6144, num_hidden_layers = 6, num_attention_heads = 16, num_key_value_heads = 8, head_dim = 128, **b)
    elif arch == "gemma3": c = T.Gemma3TextConfig(hidden_size = 1152, intermediate_size = 6912, num_hidden_layers = 6, num_attention_heads = 4, num_key_value_heads = 1, head_dim = 256, **b)
    elif arch == "qwen35": c = T.Qwen3_5TextConfig(hidden_size = 2048, intermediate_size = 6144, num_hidden_layers = 8, num_attention_heads = 8, num_key_value_heads = 2, head_dim = 256, layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 2, **b)
    m = T.AutoModelForCausalLM.from_config(c); m.to(torch.bfloat16).save_pretrained(mk)
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, **{f"x{i}": i for i in range(4, 32000)}}, unk_token = "<unk>")); t.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace(); T.PreTrainedTokenizerFast(tokenizer_object = t, unk_token = "<unk>", pad_token = "<pad>", eos_token = "<eos>", bos_token = "<bos>").save_pretrained(mk); del m
m, _ = FastModel.from_pretrained(mk, max_seq_length = 2048, load_in_4bit = False, dtype = getattr(torch, dtype)); m = FastModel.get_peft_model(m, r = 16, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 1, finetune_vision_layers = False)
P = [(n, p) for n, p in m.named_parameters() if p.requires_grad]; g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for n, p in P:
        if "lora_B" in n: p.copy_(torch.randn(p.shape, generator = g) * 0.01)
amp = dtype != "float32"
def step(x):
    with torch.autocast("cuda", torch.bfloat16, enabled = amp): l = m(input_ids = x, labels = x).loss
    l.backward(); return float(l)
G, L = {}, []
for i in range(4):
    x = torch.randint(4, 32000, (2, 1024), generator = g).cuda(); L.append(step(x))
    for n, p in P: G[f"{i}:{n}"] = p.grad.float().cpu().clone(); p.grad = None
torch.save(G, f"{d}/{arch}_{tag}.pt"); out = dict(arch = arch, dtype = dtype, tag = tag, loss = [round(x, 5) for x in L])
if dtype != "float32":
    t = []
    for i in range(26): torch.cuda.synchronize(); s = time.perf_counter(); step(x); torch.cuda.synchronize(); t.append(time.perf_counter() - s); [setattr(p, "grad", None) for _, p in P]
    out.update(ms = round(1e3 * statistics.median(t[6:]), 2), iqr = [round(1e3 * q, 2) for q in statistics.quantiles(t[6:], n = 4)[::2]])
r = f"{d}/{arch}_ref.pt"
if os.path.exists(r) and tag != "ref":
    R = torch.load(r); a = torch.cat([G[k].double().flatten() for k in R]); b = torch.cat([R[k].double().flatten() for k in R]); out.update(grad_distance_pct = round(100 * float((a - b).norm() / b.norm()), 3), grad_length_pct = round(100 * (float(a.norm() / b.norm()) - 1), 3), along_pct = round(100 * (float((a @ b) / (b @ b)) - 1), 3))
print("RR5", json.dumps(out), flush = True); os._exit(0)
