# share.py DIR TAG : the share of a small LoRA update on the experts that arrives in their output, on the path a training step takes, and which path that is.
# share = <out(+d) - out(-d), the same at 100 x d / 100> / |...|^2 : 1 = it arrives, 0 = rounded away
import collections, json, os, sys, time; import unsloth, unsloth_zoo, torch; from unsloth import FastModel as F
from unsloth_zoo.temporary_patches import moe_utils as mu, moe_lora_fold as fo, moe_grouped_fp16 as mg
print("TREES", unsloth.__file__, unsloth_zoo.__file__, torch.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", flush = True)
d, tag = sys.argv[1:3]; card = torch.cuda.is_available(); dev = "cuda" if card else "cpu"; four = "quantization_config" in json.load(open(d + "/config.json"))
m, tok = F.from_pretrained(d, max_seq_length = 4096, load_in_4bit = four, dtype = torch.bfloat16)
m = F.get_peft_model(m, r = int(os.environ.get("RANK", 16)), lora_alpha = int(os.environ.get("RANK", 16)), target_modules = ["gate_up_proj", "down_proj"], use_gradient_checkpointing = False, random_state = 3407); F.for_training(m)
C = collections.Counter()
def count(mod, name):
    f = getattr(mod, name, None)
    if f is None: return
    def g(*a, **k):
        if not torch.compiler.is_compiling(): C[name] += 1
        return f(*a, **k)
    setattr(mod, name, g)
W = [(n, x) for n, x in m.named_modules() if n.endswith(".experts")]   # PEFT wraps the experts module, once per target parameter: the outermost one is what the layer calls
n, top = W[-1] if W else [(k, v) for k, v in m.named_modules() if "expert" in k][-1]; x = top
while hasattr(x, "base_layer"): x = x.base_layer
E = W; print("WRAPPED", type(top).__name__, type(x).__name__, len(W), flush = True)
P = {k: p for k, p in top.named_parameters() if "lora_B" in k}; print("EXPERTS", type(top).__name__, [(k, tuple(p.shape), str(p.dtype)) for k, p in list(P.items())], "of", len(E), flush = True); assert P
base = [(k, type(p).__name__, str(p.dtype), tuple(p.shape)) for k, p in top.named_parameters() if "lora" not in k]; print("BASE", base[:3], flush = True)
code = x.forward; print("FORWARD", getattr(getattr(code, "__func__", code), "__module__", None), getattr(code, "__qualname__", code), flush = True)
H = next(p.shape for k, p in top.named_parameters() if "lora_A" in k); ne = getattr(x, "num_experts", None) or x.config.num_experts; hid = m.config.get_text_config().hidden_size; K = getattr(m.config.get_text_config(), "num_experts_per_tok", None) or 8
g = torch.Generator().manual_seed(1); cg = lambda *s: torch.randn(*s, generator = g)
for k, p in P.items(): p.data.zero_()
sg = {k: torch.sign(cg(*p.shape)).to(p) for k, p in P.items()}; sync = torch.cuda.synchronize if card else (lambda: None)
def setb(e):
    for k, p in P.items(): p.data.copy_(e * sg[k])
sizes = [int(v) for v in os.environ.get("TOKENS", "256,2048,8192").split(",")]
def call(h, i, w): return top(h, i, w)
for how in os.environ.get("HOW", "eager,compiled").split(","):
    if how == "compiled": torch._dynamo.reset(); fn = torch.compile(call, dynamic = True)
    else: fn = call
    for T in sizes:
        h = (cg(T, hid) * 1.0).to(dev, torch.bfloat16); skew = cg(ne) * 1.0; sc = (cg(T, ne) + skew).to(dev); w, i = torch.softmax(sc.float(), -1).topk(K, -1); w = (w / w.sum(-1, keepdim = True)).to(torch.bfloat16)
        def go(grad = True):
            hh = h.clone().requires_grad_(True); ctx = torch.autocast(dev, dtype = torch.bfloat16)
            with ctx: o = fn(hh, i, w)
            return hh, (o[0] if isinstance(o, tuple) else o)
        r = []; C.clear(); fo.LORA_FOLD_STATS.update(dict.fromkeys(fo.LORA_FOLD_STATS, 0)); fo.DECLINE_REASONS.clear(); before = dict(mg.LORA_CALLS), dict(mg.GENERIC_CALLS)
        step = float(os.environ.get("STEP", 4e-5))
        for e in (step, 100 * step):
            setb(e); u = go()[1].detach().double(); setb(-e); r.append(u - go()[1].detach().double())
        big = r[1] / 100; share = float((r[0] * big).sum() / big.square().sum()); size = float(big.norm() / u.norm()) / 2; o = None
        calls = {k: v - before[0].get(k, 0) for k, v in mg.LORA_CALLS.items() if v - before[0].get(k, 0)}, {k: v - before[1].get(k, 0) for k, v in mg.GENERIC_CALLS.items() if v - before[1].get(k, 0)}
        setb(step); S = []; FW = []; go()
        if card: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); at = torch.cuda.memory_allocated()
        for _ in range(int(os.environ.get("REP", 13))):
            sync(); s = time.perf_counter(); hh, o = go(); sync(); q = time.perf_counter(); o.backward(torch.ones_like(o)); sync(); S.append((time.perf_counter() - s) * 1e3); FW.append((q - s) * 1e3); del hh, o
        for q in top.parameters(): q.grad = None
        S, FW = sorted(S[3:]) or S, sorted(FW[3:]) or FW
        print("SHARE", json.dumps(dict(tag = tag, how = how, tokens = T, rows = round(T * K / ne, 1), share = round(share, 3), size = float(f"{size:.2g}"), ms = round(S[len(S) // 2], 3), low = round(S[0], 3), forward = round(FW[len(FW) // 2], 3), extra_mib = (torch.cuda.max_memory_allocated() - at) >> 20 if card else 0, fold = {k: v for k, v in fo.LORA_FOLD_STATS.items() if v}, why = dict(fo.DECLINE_REASONS), lora_calls = calls[0], calls = calls[1])), flush = True)
print("DONE", tag, flush = True); os._exit(0)
