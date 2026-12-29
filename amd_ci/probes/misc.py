"""misc.py TREE|stock rope DIR ; misc.py TREE cut ; misc.py TREE compile"""
import sys, os, json, traceback
tree, what = sys.argv[1:3]
if tree != "stock":
    sys.path.insert(0, os.path.abspath(tree)); import unsloth
    from unsloth import FastLanguageModel, FastModel, FastVisionModel
import torch, transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
dev = "cuda" if torch.cuda.is_available() else "cpu"
MSL, L = 80, 200
def say(**k): print("CASE", json.dumps(k), flush=True)
def scope(m):
    try: from unsloth.utils.packing import allow_overlength; return allow_overlength(m)
    except ImportError:
        import contextlib; return contextlib.nullcontext()
common = dict(vocab_size=320, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
              pad_token_id=0, bos_token_id=1, eos_token_id=2, max_position_embeddings=4096)
lf = [1.0 + 0.1 * i for i in range(8)]; sf = [1.0 + 0.02 * i for i in range(8)]
CFG = {
 "llama": ("llama", {}), "llama3": ("llama", dict(rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=64))),
 "dynamic": ("llama", dict(max_position_embeddings=128, rope_scaling=dict(rope_type="dynamic", factor=2.0))),
 "linear": ("llama", dict(rope_scaling=dict(rope_type="linear", factor=4.0))),
 "yarn": ("llama", dict(rope_scaling=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=64))),
 "phi3_long": ("phi3", dict(original_max_position_embeddings=100, rope_scaling=dict(type="longrope", long_factor=lf, short_factor=sf))),
 "phi3_short": ("phi3", dict(original_max_position_embeddings=300, rope_scaling=dict(type="longrope", long_factor=lf, short_factor=sf))),
 "qwen2": ("qwen2", {}), "qwen3": ("qwen3", {}), "mistral_swa": ("mistral", dict(sliding_window=50)), "mistral": ("mistral", dict(sliding_window=None)),
 "gemma": ("gemma", {}), "gemma2": ("gemma2", dict(sliding_window=50, query_pre_attn_scalar=16)), "granite": ("granite", {}), "cohere": ("cohere", {}),
}
def ids_mask():
    g = torch.Generator().manual_seed(1); ids = torch.randint(3, 300, (2, L), generator=g); mask = torch.ones_like(ids)
    return ids.to(dev), mask.to(dev)
if what == "rope":
    D = sys.argv[3]; os.makedirs(D, exist_ok=True); ids, mask = ids_mask()
    for name, (mt, extra) in CFG.items():
        d = f"{D}/{name}"
        try:
            if tree == "stock":
                set_seed(0); c = AutoConfig.for_model(mt, **{**common, **extra})
                m = AutoModelForCausalLM.from_config(c, attn_implementation="eager" if mt == "gemma2" else "sdpa").float(); m.save_pretrained(d)
                AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2").save_pretrained(d)
                m = AutoModelForCausalLM.from_pretrained(d, attn_implementation="eager" if mt == "gemma2" else "sdpa", torch_dtype=torch.float32).to(dev).train()
                m.model.embed_tokens.weight.requires_grad_(False)
                out = m(input_ids=ids, attention_mask=mask, use_cache=False).logits; out.float().pow(2).mean().backward()
                torch.save((out.detach().cpu(), m.model.layers[0].self_attn.o_proj.weight.grad.cpu()), d + "/ref.pt"); say(stock=name, ok=True)
                continue
            r = {}
            for msl in (512, MSL):
                m, t = FastLanguageModel.from_pretrained(d, max_seq_length=msl, load_in_4bit=False, dtype=torch.float32)
                m.train(); m.model.embed_tokens.weight.requires_grad_(False)
                m.gradient_checkpointing_enable() if False else None
                os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
                ref, g = torch.load(d + "/ref.pt")
                with scope(m):
                    out = m(input_ids=ids, attention_mask=mask, use_cache=False).logits
                if out.shape != ref.shape: r[msl] = f"shape {tuple(out.shape)}"; continue
                out.float().pow(2).mean().backward()
                gg = m.model.layers[0].self_attn.o_proj.weight.grad.cpu()
                r[msl] = dict(logit_rel=float((out.detach().cpu() - ref).norm() / ref.norm()), grad_rel=float((gg - g).norm() / g.norm()))
            say(rope=name, **{str(k): v for k, v in r.items()})
        except Exception as e:
            say(rope=name, error=f"{type(e).__name__}: {str(e)[:300]}")
elif what == "cut":
    for loader, name in [x.split("=") for x in sys.argv[3:]]:
        try:
            m, t = dict(V=FastVisionModel, M=FastModel, L=FastLanguageModel)[loader].from_pretrained(name, max_seq_length=MSL, load_in_4bit=False, dtype=torch.float32)
            bbs = [(n, x) for n, x in m.named_modules() if hasattr(x, "layers") and isinstance(x.layers, torch.nn.ModuleList) and hasattr(x, "embed_tokens")]
            r = []
            for n, bb in bbs:
                seen = []
                h = bb.layers[0].register_forward_pre_hook(lambda mod, a, k: seen.append((a[0] if a else k["hidden_states"]).shape[1]), with_kwargs=True)
                m.train()
                try: m(input_ids=torch.randint(5, 50, (2, MSL + 20), device=dev), attention_mask=torch.ones(2, MSL + 20, dtype=torch.long, device=dev))
                except Exception as e: seen.append(f"{type(e).__name__}: {str(e)[:120]}")
                h.remove(); r.append([n, type(bb).__name__, seen[:2], type(bb).forward.__module__])
            say(cut=name, loader=loader, sent=MSL + 20, seen=r)
        except Exception as e: say(cut=name, loader=loader, error=f"{type(e).__name__}: {str(e)[:300]}")
elif what == "compile":
    from torch._dynamo.utils import counters
    m, t = FastLanguageModel.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2", max_seq_length=MSL, load_in_4bit=False, dtype=torch.float32)
    m = FastLanguageModel.get_peft_model(m, r=8, target_modules=["q_proj", "v_proj"], use_gradient_checkpointing=False)
    m.train(); os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    bb = next(x for x in m.modules() if hasattr(x, "embed_tokens") and hasattr(x, "layers"))
    import contextlib
    c = torch.compile(bb); ids = torch.randint(5, 50, (2, 100), device=dev); r = []
    def go(inside):
        with (scope(m) if inside else contextlib.nullcontext()):
            o = c(input_ids=ids, use_cache=False)[0]; o.sum().backward()
        r.append([inside, o.shape[1], int(counters["stats"].get("unique_graphs", 0)), sum(counters["recompiles"].values()) if "recompiles" in counters else None])
    for x in (True, True, True, False, False, True, True, False): go(x)
    say(compile=r, cols=["in scope", "kept length", "unique graphs", "recompiles"])
