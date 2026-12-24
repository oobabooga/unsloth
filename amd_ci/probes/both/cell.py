"""GRPO's order of work on a packed GGUF MoE model with offloaded layers: checkpointed steps, a generate, steps again. Each with and
without reuse of the experts' outputs in the replay. The head's generate reads only the routed experts. Observes only."""
import json, os, pathlib, sys, traceback
os.environ["UNSLOTH_MOE_FROZEN_EXPERTS_OP"] = "1"
import unsloth, unsloth_zoo, torch, transformers, peft
from unsloth_zoo import block_swap as bs, gradient_checkpointing as ugc, kept_outputs as KO
from unsloth.models import _decode_promote as DP, gguf_packed as gp
import gguf_model as G
CPU = not torch.cuda.is_available(); dev = "cpu" if CPU else "cuda"; DT = torch.float16
assert DT is torch.float16; HEAD = hasattr(bs.BlockSwap, "lift_experts")
out = {"zoo": unsloth_zoo.__file__, "core": unsloth.__file__, "torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__, "os": sys.platform, "device": "cpu" if CPU else torch.cuda.get_device_name(0),
       "core_reuses_linears": hasattr(gp, "_keeps_output"), "has_experts": HEAD, "cases": {}}
# The model is small enough to fit: whole layers stay off the card, so the generate streams them (base) or reads routed experts (head).
bs.BlockSwap.lift = lambda self, budgets: (0, 0)
bs.BlockSwap.promote_host_to_vram = lambda self, budgets, reversible = False: (0, 0)
def params(m): return [p for p in m.parameters() if p.requires_grad]
def rel(a, b): return max(float((x.float() - y.float()).norm() / y.float().norm().clamp(min = 1e-30)) for x, y in zip(a, b))
def build(offload, **size):
    p = pathlib.Path("model"); p.mkdir(exist_ok = True); m = G.load(p, DT, **size).to(dev); layers = bs.find_decoder_layers(m)
    if not CPU: m._unsloth_block_swap = layers._unsloth_block_swap = bs.BlockSwap(layers, offload, model = m)
    m = peft.get_peft_model(m, peft.LoraConfig(r = 16, lora_alpha = 16, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"], task_type = "CAUSAL_LM"))
    g = torch.Generator().manual_seed(0)
    for n, q in m.named_parameters():
        if q.requires_grad: q.data = q.data.float(); q.data.copy_(torch.randn(q.shape, generator = g) * (0.02 if "lora_A" in n else 0.01))
    if not CPU: ugc.patch_unsloth_smart_gradient_checkpointing(dtype = DT)
    m.enable_input_require_grads(); m.gradient_checkpointing_enable(**(dict(gradient_checkpointing_kwargs = {"use_reentrant": False}) if CPU else {}))
    return m, None if CPU else layers._unsloth_block_swap
def step(m, ids):
    for q in params(m): q.grad = None
    KO.step_begin(ids.numel()); loss = m(input_ids = ids, labels = ids, use_cache = False).loss; loss.backward()
    return [float(loss.detach())], [q.grad.detach().cpu().clone() for q in params(m)]
def run(slots, **size):
    m, sw = build(size["layers"] - 1, **size); vocab = size["vocab"]; inner = m.get_base_model(); generate = DP.generate_with_decode_promote(type(inner).generate)
    ids = torch.randint(1, vocab, (1, 64 if CPU else 1024), generator = torch.Generator().manual_seed(0)).to(dev)
    prompt = torch.randint(1, vocab, (2, 48), generator = torch.Generator().manual_seed(1)).to(dev)
    if HEAD and not CPU: DP._expert_cache_room = lambda *a: lambda d: slots * sw._experts.per_slot[d]   # a cache smaller than the experts in use
    r, ref, tok = {"rows": []}, None, None
    for a in ("op", "keep", "op", "keep"):
        os.environ["UNSLOTH_GC_KEEP_OUTPUTS"] = str(int(a == "keep")); KO.reset_kept_outputs(); KO.layers_offloaded(); m.train(); taken = []
        def steps(n):
            for _ in range(n): x = step(m, ids)
            taken.append(KO.KEPT_OUTPUT_STATS["taken_experts"]); return x
        l0, g0 = steps(6); l1, g1 = steps(1)
        m.eval(); m.config.use_cache = True
        torch.manual_seed(0)
        with torch.no_grad(): t = generate(inner, input_ids = prompt, attention_mask = torch.ones_like(prompt), max_new_tokens = 24, min_new_tokens = 24, do_sample = True, pad_token_id = 0).cpu()
        ex = getattr(sw, "_experts", None); rep = ex.report() if ex is not None else None
        m.config.use_cache = False; m.train(); l2, g2 = steps(1); given_back = getattr(sw, "_experts", None) is None; l3, g3 = steps(1)
        ref, tok = ref or g0, t if tok is None else tok
        r["rows"].append(dict(arm = a, loss = l0 + l1 + l2 + l3, AA = rel(g1, g0), after = rel(g2, g1), after2 = rel(g3, g1), equal = [all(torch.equal(x, y) for x, y in zip(g, g1)) for g in (g0, g2, g3)], vs_op = rel(g2, ref), size = max(float(x.abs().max()) for x in g0), finite = all(bool(x.isfinite().all()) for g in (g0, g1, g2, g3) for x in g),
                              tokens_equal = bool(torch.equal(t, tok)), tokens = t[:, 48:].tolist(), experts = rep, given_back = given_back, taken = taken, phase = KO._STATE.phase, kinds = str(KO._STATE.kinds), stats = dict(KO.KEPT_OUTPUT_STATS)))
        print("ROW", {k: v for k, v in r["rows"][-1].items() if k != "tokens"}, flush = True)
    return r
def check(name, fn):
    try: out["cases"][name] = fn(); print("OK", name, flush = True)
    except Exception as e: out["cases"][name] = "FAIL " + repr(e)[:600] + " | " + " | ".join(f"{f.filename[-50:]}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)[-8:]); traceback.print_exc()
    open(os.environ.get("BOTH_OUT", "both.json"), "w").write(json.dumps(out, default = str))
S = dict(hidden = 1024, ffn = 256, experts = 8, layers = 3, heads = 8, kv = 2, vocab = 1024) if CPU else dict(hidden = 1024, ffn = 512, experts = 64, layers = 6, heads = 8, kv = 2, vocab = 4096)
check("steps_generate_steps", lambda: run(20, **S, plan = [("Q4_K", "Q6_K", "Q4_K")]))
print("DONE", flush = True)
