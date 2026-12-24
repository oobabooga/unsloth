"""QLoRA steps on a packed GGUF MoE model with offloaded layers: a replay that reuses kept outputs against a full replay. Observes only."""
import gc, json, os, pathlib, statistics, sys, time, traceback
for k in ("UNSLOTH_GC_KEEP_OUTPUTS", "UNSLOTH_MOE_FROZEN_EXPERTS_OP"): os.environ.pop(k, None)
import unsloth, unsloth_zoo, torch, transformers, peft
from unsloth_zoo import block_swap as bs, gradient_checkpointing as ugc
try: from unsloth_zoo import kept_outputs as KO
except ImportError: KO = None
from unsloth.models import gguf_packed as gp
import gguf_model as G
CPU = not torch.cuda.is_available()   # a dry run of this file only
dev = "cpu" if CPU else "cuda"; DT = torch.bfloat16
out = {"zoo": unsloth_zoo.__file__, "core": unsloth.__file__, "torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__, "peft": peft.__version__, "os": sys.platform,
       "device": "cpu" if CPU else torch.cuda.get_device_name(0), "core_has": hasattr(gp, "_keeps_output"), "zoo_has": KO is not None, "cases": {}}
save = lambda: open(os.environ.get("KEEP_OUT", "keep.json"), "w").write(json.dumps(out, default = str))
ARMS = ("off", "op", "keep")   # today's default on AMD | experts as one op, full replay | the same op, its output and the linears' reused
def arm(a):
    for k, v in (("UNSLOTH_GC_KEEP_OUTPUTS", "1" if a == "keep" else "0"), ("UNSLOTH_MOE_FROZEN_EXPERTS_OP", "0" if a == "off" else "1")): os.environ[k] = v
    if KO is not None: KO.reset_kept_outputs(); KO.layers_offloaded()
def step(m, ids, tokens):
    # As the trainer's training_step does it: the packed linears are reused only inside a step.
    from unsloth.kernels import dequant_cache as DC
    if KO is not None:
        KO.step_begin(tokens)
        if hasattr(DC, "KEEPING"): DC.KEEPING[0] = KO.LINEARS[0]
    try: loss = m(input_ids = ids, labels = ids, use_cache = False).loss; loss.backward()
    finally:
        if hasattr(DC, "KEEPING"): DC.KEEPING[0] = False
    return loss
def params(m): return [p for p in m.parameters() if p.requires_grad]
def sync(): None if CPU else torch.cuda.synchronize()
def rel(a, b): return max(float((x.float() - y.float()).norm() / y.float().norm().clamp(min = 1e-30)) for x, y in zip(a, b))
def build(name, offload, **size):
    p = pathlib.Path(name); p.mkdir(exist_ok = True)
    m = G.load(p, DT, **size).to(dev)
    layers = bs.find_decoder_layers(m)
    if not CPU: m._unsloth_block_swap = layers._unsloth_block_swap = bs.BlockSwap(layers, offload, model = m)
    m.config.use_cache = False
    m = peft.get_peft_model(m, peft.LoraConfig(r = 16, lora_alpha = 16, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"], task_type = "CAUSAL_LM"))
    for q in params(m): q.data = q.data.float()
    if not CPU: ugc.patch_unsloth_smart_gradient_checkpointing(dtype = DT)
    m.enable_input_require_grads(); m.gradient_checkpointing_enable(**(dict(gradient_checkpointing_kwargs = {"use_reentrant": False}) if CPU else {})); m.train()
    return m
def reset(m):
    g = torch.Generator().manual_seed(0)
    for n, q in m.named_parameters():
        if q.requires_grad: q.data.copy_(torch.randn(q.shape, generator = g) * (0.02 if "lora_A" in n else 0.01)); q.grad = None
def grads(m, vocab, seq):
    """The same step, each arm twice. Gradients against the first run without the op (rel) and against the op with a full replay (rel_op)."""
    r, ref, op = {"rows": []}, None, None
    ids = torch.randint(1, vocab, (1, seq), generator = torch.Generator().manual_seed(0)).to(dev)
    for a in ARMS * 2:
        reset(m); arm(a)
        for _ in range(4 if a == "keep" else 1):   # the first ones only measure sizes and page-lock
            for q in params(m): q.grad = None
            loss = step(m, ids, ids.numel())
        g = [q.grad.detach().cpu().clone() for q in params(m)]; ref = ref or g; op = g if op is None and a == "op" else op
        assert all(x.isfinite().all() for x in g) and max(float(x.abs().max()) for x in g) > 0
        r["rows"].append(dict(arm = a, loss = float(loss.detach()), rel = rel(g, ref), rel_op = rel(g, op) if op else None, equal_op = bool(op) and all(torch.equal(x, y) for x, y in zip(g, op)), stats = dict(KO.KEPT_OUTPUT_STATS) if KO else {}))
    return r
def train(m, vocab, seq, steps = 14, skip = 6):
    """Whole runs in turns, new tokens each step: loss, seconds per step, peak memory."""
    r = {"rows": []}
    for a in ARMS * 2:
        reset(m); arm(a); opt = torch.optim.AdamW(params(m), lr = 1e-3); losses, secs = [], []
        gc.collect(); None if CPU else (torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats())
        for i in range(steps):
            ids = torch.randint(1, vocab // 8, (1, seq), generator = torch.Generator().manual_seed(i)).to(dev)
            sync(); t = time.perf_counter()
            loss = step(m, ids, ids.numel()); opt.step(); opt.zero_grad(); sync(); secs.append(time.perf_counter() - t); losses.append(float(loss.detach()))
        import psutil
        r["rows"].append(dict(arm = a, step_s = round(statistics.median(secs[skip:]), 4), spread = [round(min(secs[skip:]), 4), round(max(secs[skip:]), 4)], first_s = [round(s, 2) for s in secs[:skip]], losses = losses,
                              peak_gib = 0 if CPU else round(torch.cuda.max_memory_allocated() / 2**30, 3), free_ram_gib = round(psutil.virtual_memory().available / 2**30, 1),
                              phase = KO._STATE.phase if KO else "", kinds = str(KO._STATE.kinds) if KO else "", stats = dict(KO.KEPT_OUTPUT_STATS) if KO else {}))
        print("ROW", r["rows"][-1], flush = True)
    return r
def check(name, fn):
    try: out["cases"][name] = fn(); print("OK", name, flush = True)
    except Exception as e: out["cases"][name] = "FAIL " + repr(e)[:600] + " | " + " | ".join(f"{f.filename[-50:]}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)[-8:]); traceback.print_exc()
    save()
def small():
    m = build("small", 5, hidden = 1024, ffn = 256, experts = 8, layers = 6, heads = 8, kv = 2, vocab = 1024, plan = [("Q4_K", "Q6_K", "Q4_K"), ("Q5_K", "Q6_K", "Q5_K"), ("Q4_K", "Q8_0", "Q8_0")])
    return grads(m, 1024, 64 if CPU else 512)
def big():
    n = 2 if CPU else 8
    m = build("big", n - 1, hidden = 1024 if CPU else 2048, ffn = 256 if CPU else 768, experts = 8 if CPU else 128, layers = n, heads = 8 if CPU else 32, kv = 4, vocab = 4096, plan = [("Q4_K", "Q6_K", "Q4_K")])
    r = grads(m, 4096, 64 if CPU else 2048); r["train"] = train(m, 4096, 64 if CPU else 4096, *((3, 1) if CPU else ())); return r
check("small", small); gc.collect()
check("big", big)
print("DONE", flush = True)
