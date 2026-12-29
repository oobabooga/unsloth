"""One arm: import unsloth_zoo from ZOO_TREE, build a random MoE with real expert sizes, time and compare to fp32."""
import collections, contextlib, json, os, sys, time, math
os.environ["UNSLOTH_IS_PRESENT"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
import torch
arm, name, parts = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
import transformers
import unsloth_zoo
import unsloth_zoo.temporary_patches.moe_experts_interface as MEI
import unsloth_zoo.temporary_patches.moe_utils as MU
import unsloth_zoo.gradient_checkpointing as GC
assert os.path.realpath(unsloth_zoo.__file__).startswith(os.path.realpath(os.environ["ZOO_TREE"])), unsloth_zoo.__file__
MEI.patch_experts_interface()
dev = torch.device("cuda")
rocm = torch.version.cuda is None
dtype = getattr(torch, os.environ.get("MOE_DTYPE", "bfloat16" if rocm else "float16"))
def out(kind, **kw):
    print("RESULT " + json.dumps(dict(kind = kind, arm = arm, model = name, tf = transformers.__version__, **kw)), flush = True)

CFG = dict(
    glm = ("glm4_moe_lite", dict(hidden_size = 2048, intermediate_size = 10240, moe_intermediate_size = 1536, n_routed_experts = 64,
        n_shared_experts = 1, num_experts_per_tok = 4, num_attention_heads = 20, num_key_value_heads = 20, n_group = 1, topk_group = 1,
        first_k_dense_replace = 1, num_hidden_layers = 3, q_lora_rank = 768, kv_lora_rank = 512, qk_nope_head_dim = 192,
        qk_rope_head_dim = 64, v_head_dim = 256, norm_topk_prob = True, routed_scaling_factor = 1.8,
        mlp_layer_types = ["dense", "sparse", "sparse"])),
    granite = ("granitemoe", dict(hidden_size = 1536, intermediate_size = 512, num_local_experts = 40, num_experts_per_tok = 8,
        num_attention_heads = 24, num_key_value_heads = 8, num_hidden_layers = 4, attention_multiplier = 0.015625,
        embedding_multiplier = 12.0, logits_scaling = 6.0, residual_multiplier = 0.22, tie_word_embeddings = True)),
    olmoe = ("olmoe", dict(hidden_size = 2048, intermediate_size = 1024, num_experts = 64, num_experts_per_tok = 8,
        num_attention_heads = 16, num_key_value_heads = 16, num_hidden_layers = 3)),
)
kind, kw = CFG[name]
cfg = transformers.AutoConfig.for_model(kind, vocab_size = 8192, max_position_embeddings = 4096, pad_token_id = 0, bos_token_id = 1,
                                        eos_token_id = 2, **kw)

counts = collections.Counter()
def wrap(mod, attr, label):
    fn = getattr(mod, attr, None)
    if fn is None: return
    def w(*a, **k):
        counts[label + ("/grad" if torch.is_grad_enabled() else "")] += 1
        return fn(*a, **k)
    setattr(mod, attr, w)
wrap(MEI, "_TRANSFORMERS_GROUPED_MM", "tf_grouped")
wrap(MEI, "_TRANSFORMERS_BATCHED_MM", "tf_batched")
wrap(MEI, "_forward_dense_with_expert_lora", "ours")

def build(dt, seed = 0):
    torch.manual_seed(seed)
    m = transformers.AutoModelForCausalLM.from_config(cfg, dtype = dtype)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.normal_(std = 0.02)
    m.generation_config.eos_token_id = None
    return m.to(dt).to(dev)

def sync(): torch.cuda.synchronize()

props = torch.cuda.get_device_properties(0)
m = build(dtype).eval()
ex = [x for x in m.modules() if hasattr(x, "gate_up_proj")][0]
H = cfg.hidden_size
info = dict(card = torch.cuda.get_device_name(0), arch = getattr(props, "gcnArchName", None), cap = list(torch.cuda.get_device_capability(0)),
            torch = torch.__version__, dtype = str(dtype), impl = str(getattr(ex.config, "_experts_implementation", None)), cls = type(ex).__name__,
            own_forward = MEI._forward_is_unsloth(type(ex).forward))
canuse = getattr(MEI, "_TRANSFORMERS_CAN_USE_GROUPED_MM", None)
try:
    import transformers.integrations.moe as tfm
    info["can_use_grouped_mm"] = bool(tfm._can_use_grouped_mm(torch.zeros(8, H, dtype = dtype, device = dev), ex.gate_up_proj.transpose(-2, -1), None))
    if hasattr(tfm, "get_best_experts_implementation"):
        with torch.no_grad():
            info["choice"] = {n: tfm.get_best_experts_implementation(ex, torch.zeros(n, H, dtype = dtype, device = dev),
                              torch.zeros(n, cfg.num_experts_per_tok, dtype = torch.long, device = dev)) for n in (1, 2, 4, 8, 16, 32, 64)}
except Exception as e:
    info["err"] = repr(e)
out("info", **info)

if "decode" in parts:
    P, NEW = 32, 48
    for n in (1, 2, 4, 8):
        g = torch.Generator().manual_seed(n)
        ids = torch.randint(3, 8192, (n, P), generator = g).to(dev)
        kwg = dict(attention_mask = torch.ones_like(ids), do_sample = False)
        m.generate(ids, max_new_tokens = 8, **kwg)
        ts = []
        counts.clear()
        for r in range(5):
            sync(); t = time.perf_counter(); m.generate(ids, max_new_tokens = 1, **kwg); sync(); t1 = time.perf_counter()
            toks = m.generate(ids, max_new_tokens = 1 + NEW, **kwg); sync(); t2 = time.perf_counter()
            ts.append(((t2 - t1) - (t1 - t)) / NEW * 1e3)
        ts.sort()
        out("decode", n = n, ms = round(ts[2], 2), lo = round(ts[0], 2), hi = round(ts[-1], 2), routes = dict(counts),
            peak = round(torch.cuda.max_memory_allocated() / 2**30, 2), tokhash = hash(tuple(toks.flatten().tolist())))

def cached_logits(model, seq, P):
    """One-token steps over a fixed text, inside generate()'s decode switch where this transformers has one."""
    hook = getattr(model, "_optimize_model_for_decode", None)
    res = []
    with torch.no_grad():
        o = model(seq[:, :P], use_cache = True)
        past = o.past_key_values
        with hook() if hook else contextlib.nullcontext():
            for t in range(P, seq.shape[1]):
                o = model(seq[:, t:t + 1], past_key_values = past, use_cache = True)
                res.append(o.logits[:, -1].float())
    return torch.stack(res)

if "acc" in parts:
    P, NEW = 16, 32
    for seed in range(int(os.environ.get("SEEDS", "3"))):
        if seed: m = None; torch.cuda.empty_cache(); m = build(dtype, seed).eval()
        seqs = {n: torch.randint(3, 8192, (n, P + NEW), generator = torch.Generator().manual_seed(100 * seed + n)).to(dev) for n in (1, 4, 8)}
        counts.clear()
        got = {n: cached_logits(m, s, P) for n, s in seqs.items()}
        routes = dict(counts)
        m = None; torch.cuda.empty_cache()
        ref = build(torch.float32, seed).eval()
        ref.set_experts_implementation("eager") if hasattr(ref, "set_experts_implementation") else None
        for n, s in seqs.items():
            a, b = got[n], cached_logits(ref, s, P)
            la, lb = a.log_softmax(-1), b.log_softmax(-1)
            out("acc", seed = seed, n = n, rms = float((a - b).pow(2).mean().sqrt()), ref_rms = float(b.pow(2).mean().sqrt()),
                kl = float((lb.exp() * (lb - la)).sum(-1).mean()), argmax_same = float((a.argmax(-1) == b.argmax(-1)).float().mean()),
                steps = int(a.shape[0] * a.shape[1]), routes = routes)
        ref = None; torch.cuda.empty_cache()
    m = build(dtype).eval() if "train" in parts else None

if "train" in parts:
    from peft import LoraConfig, get_peft_model
    m = None; torch.cuda.empty_cache()
    B, T = (int(x) for x in os.environ.get("TRAIN_SHAPE", "2,1024").split(","))
    ids = torch.randint(3, 8192, (B, T), generator = torch.Generator().manual_seed(7)).to(dev)
    names = ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"] if name == "glm" else ["q_proj", "k_proj", "v_proj", "o_proj"]
    def lora(dt):
        mm = build(dt)
        for p in mm.parameters(): p.requires_grad_(False)
        torch.manual_seed(3)
        pm = get_peft_model(mm, LoraConfig(r = 16, lora_alpha = 16, target_modules = names))
        torch.manual_seed(4)
        for k, p in pm.named_parameters():
            if p.requires_grad:
                p.data = (torch.randn(p.shape, dtype = torch.float32) * 0.01).to(dev)
        return pm.train()
    SCALE = 1024.0
    def step(pm, amp, gc):
        pm.zero_grad(set_to_none = True)
        with torch.autocast("cuda", dtype = dtype, enabled = amp):
            loss = pm(input_ids = ids, labels = ids, use_cache = False).loss
        (loss * SCALE).backward()
        return loss.detach()
    def grads(pm): return {k: p.grad.float().cpu() / SCALE for k, p in pm.named_parameters() if p.grad is not None}
    def gc_on(pm, how):
        if how == "none": return
        pm.enable_input_require_grads()
        pm.base_model.model.gradient_checkpointing_enable()
        fn = {"unsloth": GC.unsloth_checkpoint, "unsloth_reentrant": lambda f, *a, **k: GC.Unsloth_Gradient_Checkpointer.apply(f, *a), "torch": None}[how]
        if fn is not None:
            for x in pm.modules():
                if hasattr(x, "_gradient_checkpointing_func"): x._gradient_checkpointing_func = fn
    saved = {}
    for how in os.environ.get("GCS", "none,unsloth_reentrant,unsloth").split(","):
        try:
            pm = lora(dtype); gc_on(pm, how)
            for _ in range(3): step(pm, True, how)
            torch.cuda.reset_peak_memory_stats(); counts.clear(); GC.MOE_GC_ROUTING_STATS.clear()
            ts = []
            for _ in range(12):
                sync(); t = time.perf_counter(); loss = step(pm, True, how); sync(); ts.append((time.perf_counter() - t) * 1e3)
            ts.sort()
            saved[how] = (loss.item(), grads(pm))
            out("train", gc = how, ms = round(ts[6], 1), lo = round(ts[0], 1), hi = round(ts[-1], 1), loss = loss.item(), routes = dict(counts),
                peak = round(torch.cuda.max_memory_allocated() / 2**30, 2), routing = dict(GC.MOE_GC_ROUTING_STATS))
        except Exception as e:
            out("train", gc = how, error = repr(e)[:400])
        pm = None; torch.cuda.empty_cache()
    try:
        ref = lora(torch.float32)
        ref.base_model.model.set_experts_implementation("eager")
        gc_on(ref, "torch")
        l = step(ref, False, "torch").item(); g = grads(ref)
        den = math.sqrt(sum(float(v.double().pow(2).sum()) for v in g.values()))
        for how, (loss, gg) in saved.items():
            assert gg.keys() == g.keys()
            err = math.sqrt(sum(float((gg[k].double() - g[k].double()).pow(2).sum()) for k in g)) / den
            dot = sum(float((gg[k].double() * g[k].double()).sum()) for k in g)
            nn_ = math.sqrt(sum(float(v.double().pow(2).sum()) for v in gg.values()))
            out("grad", gc = how, rel_err = err, cos = dot / den / nn_, loss = loss, ref_loss = l, grad_norm = nn_, ref_norm = den)
    except Exception as e:
        out("grad", error = repr(e)[:400])
out("done")
