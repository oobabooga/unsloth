# Q4X: tiny random Qwen4-35B-A3B copies from the real config (real vocab + tokenizer), sized so the MoE / QSA
# kernels see 16-byte-aligned dims. usage: make_tiny.py CFG_DIR OUT_ROOT
import json, os, re, shutil, sys, torch
src, root = sys.argv[1], sys.argv[2]
import transformers
from transformers import AutoConfig
cfg = json.load(open(os.path.join(src, "config.json")))
t = cfg["text_config"]
t.update(dict(
    hidden_size=512, num_hidden_layers=8,
    layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
    num_attention_heads=4, num_key_value_heads=2, head_dim=128,
    linear_key_head_dim=64, linear_value_head_dim=64, linear_num_key_heads=4, linear_num_value_heads=8,
    num_experts=32, num_experts_per_tok=4, moe_intermediate_size=256, shared_expert_intermediate_size=256,
    hc_lowrank=64, ple_embed_dim=512, ngram_vocab_size_base=4000, make_ngram_vocab_size_divisible_by=64,
    indexer_n_heads=2, indexer_head_dim=64, indexer_budget=64, indexer_compress_ratio=4,
    max_position_embeddings=8192,
))
t["rope_parameters"]["mrope_section"] = [6, 5, 5]  # head_dim 128 x partial 0.25 = 16 pairs
print("mrope", t["rope_parameters"])
v = cfg["vision_config"]
v.update(dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=t["hidden_size"]))

def copy_side(out):
    for f in os.listdir(src):
        if f in ("config.json",) or f.endswith(".safetensors"): continue
        s = os.path.join(src, f)
        d = os.path.join(out, f)
        if os.path.exists(d): continue
        (shutil.copytree if os.path.isdir(s) else shutil.copy)(s, d)

# 1. qwen4_moe VLM (unsloth/Qwen4-35B-A3B layout: fused expert stacks)
out = os.path.join(root, "q4m"); os.makedirs(out, exist_ok=True)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
config = AutoConfig.from_pretrained(out)
torch.manual_seed(0)
from transformers import AutoModelForImageTextToText
model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
print(type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e6, "M")
model.save_pretrained(out)
from safetensors.torch import load_file, save_file
for p in [os.path.join(out, f) for f in os.listdir(out) if f.endswith(".safetensors")]:
    sd = load_file(p); fused = {}; experts = {}
    for k, w in sd.items():
        m = re.match(r"(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", k)
        if m: experts.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = w
        else: fused[k] = w
    for pre, d in experts.items():
        E = len(d)
        fused[pre + ".gate_up_proj"] = torch.stack([torch.cat([d[e]["gate_proj"], d[e]["up_proj"]], 0) for e in range(E)]).contiguous()
        fused[pre + ".down_proj"] = torch.stack([d[e]["down_proj"] for e in range(E)]).contiguous()
    save_file(fused, p, metadata={"format": "pt"})
    print("experts per-expert keys:", sum(1 for k in sd if ".experts." in k), "fused keys:", sum(1 for k in fused if ".experts." in k))
copy_side(out)

# 2. qwen4_exp text model: the class the qwen4exp GGUF (unsloth/Qwen4-35B-A3B-GGUF) loads into
out2 = os.path.join(root, "q4x"); os.makedirs(out2, exist_ok=True)
tc = dict(t); tc.pop("model_type", None)
for k in ("bos_token_id", "eos_token_id"): tc.setdefault(k, t.get(k))
cfg2 = AutoConfig.for_model("qwen4_exp_text", **tc)
cfg2.architectures = ["Qwen4ExpForCausalLM"]
torch.manual_seed(0)
m2 = transformers.Qwen4ExpForCausalLM(cfg2).to(torch.bfloat16)
print(type(m2).__name__, sum(p.numel() for p in m2.parameters()) / 1e6, "M")
m2.save_pretrained(out2)
copy_side(out2)
print(sorted(os.listdir(out)), sorted(os.listdir(out2)))

# Random init leaves some tensors all zero (PLE conv1d, zero-centred norms): give them small random values so the
# GGUF verifier's all-zero check and the kernels see real data.
from safetensors.torch import load_file as _lf, save_file as _sf
g = torch.Generator().manual_seed(1)
for d in (out, out2):
    p = os.path.join(d, "model.safetensors"); sd = _lf(p); n = 0
    for k, w in sd.items():
        if w.is_floating_point() and w.numel() > 1 and float(w.abs().max()) == 0.0:
            sd[k] = (torch.randn(w.shape, generator=g) * 0.05).to(w.dtype); n += 1
    _sf(sd, p, metadata={"format": "pt"}); print(d, "filled all-zero tensors:", n)
