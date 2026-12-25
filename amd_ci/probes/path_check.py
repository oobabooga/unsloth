"""gfx1151 told it is a refused arch: which attention path do training calls take, base and head? Observes only."""
import argparse, json, os, subprocess, sys
p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--child"); a, _ = p.parse_known_args()
if not a.child:
    obs = {"arms": {}}
    arms = {
        "tiled_default": {}, "tiled_unsloth_gc": {"GC": "unsloth"}, "no_compile": {"UNSLOTH_ROCM_TILED_ATTENTION": "0", "UNSLOTH_BLOCK_COMPILE": "0"}, "math_hf": {"UNSLOTH_ROCM_TILED_ATTENTION": "0"},
        "math_unsloth_gc": {"UNSLOTH_ROCM_TILED_ATTENTION": "0", "GC": "unsloth"},
        "math_block_compile": {"UNSLOTH_ROCM_TILED_ATTENTION": "0", "UNSLOTH_BLOCK_COMPILE": "1", "GC": "unsloth"},
        "math_no_gc": {"UNSLOTH_ROCM_TILED_ATTENTION": "0", "GC": "0"},
        "fused_ref": {"UNSLOTH_ROCM_TILED_ATTENTION": "0", "ALLOW": "1"},
        "fullgraph": {"UNSLOTH_ROCM_TILED_ATTENTION": "0"},
    }
    for n, e in arms.items():
        out = os.path.abspath(f"child_{n}.json")
        if os.path.exists(out): os.remove(out)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", n, "--out", out], env={**os.environ, **e}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1500)
        obs["arms"][n] = json.load(open(out)) if os.path.exists(out) else {"error": r.stdout[-1500:]}
        print("ARM", n, json.dumps(obs["arms"][n])[:1500], flush=True)
        if "error" in obs["arms"][n]: print(r.stdout[-3000:], flush=True)
    json.dump(obs, open(a.out, "w"), indent=1) if a.out else None
    sys.exit(0)

import torch
import unsloth
from unsloth.utils import rocm_sdpa_check as chk, attention_dispatch as ad
arch = torch.cuda.get_device_properties(0).gcnArchName
if os.environ.get("ALLOW") != "1": chk._REFUSED_ARCHS = (str(arch).split(":")[0],)
res = {"arch": arch, "torch": torch.__version__, "file": ad.__file__, "ckpt_is_torch": None}
n = {"chunked": 0, "one_call": 0, "replayed": 0}
if hasattr(ad, "_rocm_chunked_math_sdpa"):
    f, r = ad._rocm_chunked_math_sdpa, ad._math_sdpa_rows
    def w(*x):
        if torch.compiler.is_compiling(): return f(*x)
        o = f(*x); n["one_call" if o is None else "chunked"] += 1; return o
    def rr(*x):
        n["replayed"] += 1; return r(*x)
    if a.child != "fullgraph": ad._rocm_chunked_math_sdpa, ad._math_sdpa_rows = w, rr
    res["ckpt_is_torch"] = [ad._torch_checkpoint.__globals__["__name__"], ad._torch_checkpoint.__name__]
if a.child == "fullgraph":
    import torch.nn.functional as F
    res["compile"] = {}
    q = torch.randn(1, 16, 1600, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    for name in ("unsloth", "hf"):
        fn = (lambda x: ad.scaled_dot_product_attention(x, x, x, is_causal=True)) if name == "unsloth" else (lambda x: F.scaled_dot_product_attention(x, x, x, is_causal=True))
        eager = fn(q); torch._dynamo.reset(); torch._dynamo.utils.counters.clear()
        try:
            c = torch.compile(fn, fullgraph=True); o = c(q); o.float().sum().backward()
            res["compile"][name] = {"ok": True, "breaks": sum(torch._dynamo.utils.counters["graph_break"].values()), "graphs": torch._dynamo.utils.counters["stats"].get("unique_graphs"), "max_diff": float((o - eager).abs().max())}
        except Exception as e: res["compile"][name] = {"ok": False, "error": repr(e)[:400]}
    json.dump(res, open(a.out, "w")); sys.exit(0)
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
from unsloth import FastLanguageModel
d = os.path.abspath("tiny_qwen3")
if not os.path.exists(d + "/config.json"):
    torch.manual_seed(0)
    Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=512, intermediate_size=1024, num_hidden_layers=4, num_attention_heads=32, num_key_value_heads=8, head_dim=128, max_position_embeddings=16384)).to(torch.float16).save_pretrained(d)
    AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B").save_pretrained(d)
model, tok = FastLanguageModel.from_pretrained(d, max_seq_length=8192, load_in_4bit=True, dtype=torch.float16)
gc = {"unsloth": "unsloth", "0": False}.get(os.environ.get("GC", "hf"), True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing=gc, random_state=3407)
model.train(); T = 3072
res["short"] = []
opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=1e-3)
g = torch.Generator().manual_seed(1); res["loss"] = []; res["steps"] = []; res["gn"] = []
torch._dynamo.utils.counters.clear()
for s in range(6):
    if s == 4: T = 768
    ids = torch.randint(100, 5000, (1, T), generator=g).cuda()
    for k in n: n[k] = 0
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", torch.float16): loss = model(input_ids=ids, labels=ids).loss
    fwd = dict(n); loss.backward()
    res["gn"].append(round(float(torch.nn.utils.clip_grad_norm_([x for x in model.parameters() if x.requires_grad], 1.0)), 5)); opt.step(); opt.zero_grad()
    res["loss"].append(round(float(loss), 5)); res["steps"].append({"fwd": fwd, "all": dict(n), "peak_mib": torch.cuda.max_memory_allocated() >> 20})
from unsloth.kernels.rocm_attention import ROCM_TILED_STATS
res["tiled"] = dict(ROCM_TILED_STATS); res["breaks"] = {str(k)[:200]: v for k, v in torch._dynamo.utils.counters["graph_break"].items()}; res["graphs"] = torch._dynamo.utils.counters["stats"].get("unique_graphs")
json.dump(res, open(a.out, "w"))
