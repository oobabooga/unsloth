"""One model slice in one format as a user runs it: SFT at four lengths, GRPO, decoding at 1 / 4 / 16 rows, then where the time of a step and of a token goes. nq.py MODEL FORMAT"""
import collections, gc, json, os, sys, threading, time, statistics, traceback
MODEL, FMT = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); O = os.path.abspath(os.environ.get("OUT", "out")); SL = os.path.abspath(os.environ.get("SLICES", "sl")); TAG = f"{MODEL} {FMT} " + os.environ["EXP"]; os.environ.setdefault("UNSLOTH_NEMOCHONK_COMPACT", "0")
import unsloth, torch, datasets, transformers, unsloth_zoo
from unsloth import FastLanguageModel as FM
def as_main():
    from unsloth_zoo import rocm_expert_tiles as RT_; from unsloth_zoo.gguf_kernels import ops as o_; RT_._GGUF_ARCHS = (); RT_._CARD.clear(); k = 0
    for x in list(sys.modules.values()):
        if hasattr(x, "_rocm_joins_lora"): x._rocm_joins_lora = lambda *a, **k: False; k += 1
    print("AS MAIN", k, "copies", RT_._card(0), flush = True)
if os.environ.get("G11") == "0": as_main()
from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer
from torch.profiler import profile, ProfilerActivity as PA, record_function as RF
sys.path.insert(0, H); import prof
C = torch.cuda; on = C.is_available(); G = 2**30; SEQ = 2048; SEED = 3407; sync = C.synchronize if on else (lambda: None)
rows = json.load(open(H + "/rows.json")); chat = lambda r: f"User: {r['p']}\n\nAssistant: {r['a']}\n"; BAD = []; M = {}
def peak(): return {"peak": round(C.max_memory_allocated() / G, 2), "now": round(C.memory_allocated() / G, 2)} if on else {}
def part(what, f):
    gc.collect(); on and (C.empty_cache(), C.reset_peak_memory_stats()); t = time.time()
    try: d = f() or {}
    except BaseException as e: traceback.print_exc(); d = {"error": f"{type(e).__name__}: {str(e)[:300]}"}; BAD.append(what); e.__traceback__ = None
    print("ARM", TAG, what, json.dumps(dict(d, s = round(time.time() - t, 1), **peak())), flush = True); return d
class CB(transformers.TrainerCallback):
    def __init__(s): s.t, s.loss = [], []
    def on_step_begin(s, a, st, c, **k): sync(); s.b = time.perf_counter()
    def on_step_end(s, a, st, c, **k): sync(); s.t.append(round((time.perf_counter() - s.b) * 1e3, 1))
    def on_log(s, a, st, c, logs = None, **k):
        if "loss" in logs: s.loss.append(round(float(logs["loss"]), 3))
    def out(s): late = sorted(s.t[len(s.t) // 3:]); return {"ms": round(statistics.median(late), 1), "p10": late[len(late) // 10], "p90": late[len(late) * 9 // 10], "first": s.t[:2], "loss": s.loss[-2:]}
def load():
    d = {"load8": "bf16", "nvfp4": "bf16", "mxfp4": "bf16", "bnb4": "bf16", "int8": "bf16"} .get(FMT, FMT) if MODEL == "gemma4" else {"bnb4": "bf16", "int8": "bf16", "nvfp4": "bf16", "mxfp4": "bf16", "fly8": "bf16"}.get(FMT, FMT) if MODEL == "q38" else {"bnb4": "rel"}.get(FMT, FMT); p = f"{SL}/{MODEL}_{d}"
    kw = {"bnb4": dict(load_in_4bit = True), "int8": dict(load_in_8bit = True), "nvfp4": dict(load_in_4bit = "nvfp4"), "mxfp4": dict(load_in_4bit = "mxfp4"), "fly8": dict(load_in_fp8 = True), "load8": dict(load_in_fp8 = True)}.get(FMT, {})
    if os.path.exists(p + "/slice.gguf"): kw = dict(gguf_file = "slice.gguf", gguf_packed = True)
    if on and FMT == "bf16": C.empty_cache()
    m, tok = FM.from_pretrained(p, max_seq_length = SEQ, dtype = None, **dict(dict(load_in_4bit = False), **kw)); seen = collections.Counter(); d = {"load_" + k: v for k, v in peak().items()}
    for n, x in m.named_parameters():
        k = n.split(".")[-1] if n.split(".")[-1] != "weight" else n.split(".")[-2]
        if "visual" not in n and x.numel() > 1e6: seen[f"{'experts.' if '.experts' in n else ''}{k} {type(x).__name__} {str(x.dtype)[6:]} {x.device.type}"] += 1
    m = FM.get_peft_model(m, r = int(os.environ.get("RANK", 16)), lora_alpha = int(os.environ.get("RANK", 16)), random_state = SEED, use_gradient_checkpointing = "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"], target_parameters = ["experts.gate_up_proj", "experts.down_proj"])
    M.update(m = m, tok = tok, tk = getattr(tok, "tokenizer", tok)); lora = collections.Counter(type(x).__name__ for x in m.modules() if hasattr(x, "lora_A")); return dict(d, weights = seen, lora = lora, trained = sum(x.numel() for x in m.parameters() if x.requires_grad), tree = [unsloth.__file__, unsloth_zoo.__file__])
if not on:  # the CPU loader leaves these out
    from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe as p1
    from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4 as p2
    p1(); p2()
if "error" in part("load", load): os._exit(1)
if os.environ.get("G11") == "0": as_main()
m, tk = M["m"], M["tk"]
def share(i): c = torch.bincount(i.reshape(-1), minlength = NE).float().sort(descending = True)[0]; return (c[:NE // 10].sum() / c.sum()).item()
def skew(goal = .4):
    """The weights are repeated pieces of the real ones, so the routing would not be real: the routers get a fixed spread, so that the busiest 10% of the experts take 40% of the tokens"""
    global NE
    R = [(n, x) for n, x in m.named_modules() if type(x).__name__.endswith("TopKRouter")]; x = torch.tensor([sum((tk(chat(q), add_special_tokens = False)["input_ids"] for q in rows[:12]), [])[:1024 if on else 256]], device = m.device); out = {}
    for n, g in R:
        got = []; h = g.register_forward_hook(lambda _m, a, o: got.append(a[0].detach().reshape(-1, a[0].shape[-1])))
        with torch.no_grad(), torch.compiler.set_stance("force_eager"): m(input_ids = x, use_cache = False)
        h.remove(); f = got[0]; w = g.weight; NE = w.shape[0]; b = torch.randn(NE, generator = torch.Generator().manual_seed(1)).to(w.device); bias = getattr(g, "e_score_correction_bias", None); q = w if bias is None else bias; q0 = q.detach().clone(); u = f.float().mean(0); u = u / u.square().sum()
        def put(s): q.data.copy_((q0.float() + s * (b[:, None] * u if bias is None else b)).to(q.dtype))
        with torch.no_grad(), torch.autocast(m.device.type, enabled = False):
            see = lambda s: (put(s), share(g(f.to(w.dtype) if bias is None else f)[2]))[1]; was = see(0); lo, hi = 0., 64.
            if was > goal: a = g(f.to(w.dtype) if bias is None else f)[0].float(); a = (a if bias is None or g.bias_on_logits else a.sigmoid()).mean(0); b, hi = a.mean() - a, 1.5; b = b - (0 if bias is None else q0.float() - q0.float().mean())  # too uneven: take part of the experts' own means away
            up = was < goal
            for _ in range(16): mid = (lo + hi) / 2; lo, hi = (mid, hi) if (see(mid) < goal) == up else (lo, mid)
            now = see(hi)
        out[n.split("layers.")[-1]] = [round(was, 3), round(now, 3)]
    return {"busiest_tenth_before_after": out}
part("routing", skew)
def natural():
    global NE
    R = [(n, x) for n, x in m.named_modules() if "Router" in type(x).__name__ and not type(x).__name__.endswith("TopKRouter")]; out = {}; x = torch.tensor([sum((tk(chat(q), add_special_tokens = False)["input_ids"] for q in rows[:12]), [])[:1024 if on else 256]], device = m.device)
    def see(name):
        def h(_m, a, o): i = next(t for t in o if torch.is_tensor(t) and not t.is_floating_point()); out[name] = round(share(i), 3)
        return h
    NE = m.config.get_text_config().num_experts; H = [g.register_forward_hook(see(n.split("layers.")[-1])) for n, g in R]
    with torch.no_grad(), torch.compiler.set_stance("force_eager"): m(input_ids = x, use_cache = False)
    [h.remove() for h in H]; return {"busiest_tenth": out}
if MODEL == "gemma4": part("natural routing", natural)
BASE = dict(gradient_accumulation_steps = 1, learning_rate = 1e-4, logging_steps = 1, report_to = "none", save_strategy = "no", seed = SEED, warmup_steps = 0, lr_scheduler_type = "constant", output_dir = f"{O}/o", optim = "adamw_torch_fused" if on else "adamw_torch")
def ids(n): return datasets.Dataset.from_list([{"text": tk.decode(tk(chat(rows[i % len(rows)]) * (1 + n // 60), add_special_tokens = False)["input_ids"][:n])} for i in range(128)])
def trainer(bs, tokens, steps, packing = False):
    tokens = tokens if on else tokens // 8
    cb = CB(); ds = datasets.Dataset.from_list([{"text": chat(r)} for r in rows]) if packing else ids(tokens)
    tr = SFTTrainer(model = m, processing_class = tk, train_dataset = ds, callbacks = [cb], args = SFTConfig(**BASE, per_device_train_batch_size = bs, max_steps = steps if on else 2, dataset_text_field = "text", max_length = tokens, packing = packing, dataset_num_proc = 1)); return tr, cb
def sft(bs, tokens, steps, packing = False, split = False):
    tr, cb = trainer(bs, tokens, steps, packing); tr.train(); r = cb.out(); M["cell"] = r["ms"]
    if split: where(tr, f"P{tokens}")
    return r
def where(tr, tag):
    """The trainer's own step on one of its batches, with marks for forward, backward and optimizer"""
    x = max((b for b, _ in zip(tr.get_train_dataloader(), range(20))), key = lambda b: b["input_ids"].numel()); x = {k: v.to(m.device) if torch.is_tensor(v) else v for k, v in x.items()}; opt = tr.optimizer; mod = tr.model_wrapped if getattr(tr, "model_wrapped", None) is not None else tr.model; mod.train(); print("BATCH", TAG, tag, {k: tuple(v.shape) for k, v in x.items() if torch.is_tensor(v)}, flush = True)
    loss0, back0 = tr.compute_loss, tr.accelerator.backward
    def loss(*a, **k):
        with RF("PHASE|forward"): return loss0(*a, **k)
    def back(*a, **k):
        with RF("PHASE|backward"): return back0(*a, **k)
    tr.compute_loss, tr.accelerator.backward = loss, back
    def step():
        tr.training_step(mod, dict(x))
        with RF("PHASE|optimizer"): opt.step(); opt.zero_grad(set_to_none = True)
    step(); step()
    try: prof.run(m, step, O, tag = f"{MODEL}_{FMT}_{tag}", tmp = f"{O}/t_{MODEL}_{FMT}.json", card = on)
    finally: tr.compute_loss, tr.accelerator.backward = loss0, back0
def grpo():
    cb = CB(); g0 = m.generate; gen = []; NEW = 96 if on else 3
    def timed(*a, **k): sync(); t = time.perf_counter(); o = g0(*a, **k); sync(); gen.append(round((time.perf_counter() - t) * 1e3)); return o
    m.generate = timed
    try: GRPOTrainer(model = m, processing_class = tk, reward_funcs = [lambda completions, **k: [float((len(x) * 7) % 11) for x in completions]], train_dataset = datasets.Dataset.from_list([{"prompt": r["p"]} for r in rows]), callbacks = [cb], args = GRPOConfig(**{k: v for k, v in dict(BASE, per_device_train_batch_size = 4, num_generations = 4, max_steps = 7 if on else 1, max_completion_length = NEW, generation_kwargs = {"min_new_tokens": NEW}).items() if k in GRPOConfig.__dataclass_fields__})).train()
    finally: m.__dict__.pop("generate", None)
    return dict(cb.out(), generate_ms = gen, all_ms = cb.t)
def decode(n):
    FM.for_inference(m); tk.padding_side = "left"; tk.pad_token = tk.pad_token or tk.eos_token; b = tk([chat(r)[:160] for r in rows[:n]], return_tensors = "pt", padding = True).to(m.device); b.pop("token_type_ids", None); A, B = (8, 72) if on else (2, 4)
    def go(k): sync(); t = time.perf_counter(); m.generate(**b, max_new_tokens = k, min_new_tokens = k, do_sample = False); sync(); return time.perf_counter() - t
    go(B); go(B); d = {"prompt": list(b["input_ids"].shape), "ms_per_token": round(min((go(B) - go(A)) / (B - A) * 1e3 for _ in range(3)), 2)}
    if on:
        with profile(activities = [PA.CUDA, PA.CPU]) as p: go(B)
        t = f"{O}/d_{MODEL}_{FMT}.json"; p.export_chrome_trace(t); E = json.load(open(t))["traceEvents"]; os.remove(t); K, _ = prof.gpu(E); K = K[len(K) // 4:]; U = prof.union([(k[0], k[0] + k[1]) for k in K]); span = U[-1][1] - U[0][0]; T = (B - 1) * .75
        kn = collections.defaultdict(lambda: [0, 0.])
        for k in K: kn[k[2][:60]][0] += 1; kn[k[2][:60]][1] += k[1] / 1e3 / T
        c, o1, o2 = prof.compiled(E, K); d.update(gpu_busy = round(sum(b - a for a, b in U) / span, 3), kernels_ms_per_token = round(sum(k[1] for k in K) / 1e3 / T, 2), kernels_per_token = round(len(K) / T), runtime_launches_per_token = round(sum(e.get("cat") == "cuda_runtime" and "Launch" in e["name"] for e in E) / B), top = [(round(v[1], 2), round(v[0] / T, 1), k) for k, v in sorted(kn.items(), key = lambda z: -z[1][1])[:8]])
    from unsloth.models.nemochonk.modeling import NEMOCHONK_STATS as NS; d["fused_steps"] = NS["fused_steps"]; NS["fused_steps"] = 0
    try:
        from unsloth.models import _generic_decode_graphs as dg; d["graphs"] = str(dg.stats(m))[:400]
    except Exception as e: d["graphs"] = str(e)[:200]
    try: from unsloth.kernels.gguf_generic_decode import GGUF_GENERIC_DECODE_STATS as S; d["one_launch_calls"] = dict(S); S.update(base = 0, lora = 0)
    except Exception as e: d["one_launch_calls"] = str(e)
    FM.for_training(m); return d
from unsloth_zoo.gguf_kernels import ops as go
from unsloth_zoo import mxfp4_gemm as mxg
EXP = os.environ["EXP"]; SEEN = collections.Counter()
STATS = lambda: dict(gguf_kernel = go.GROUPED_ADDEND_STATS["kernel"], gguf_after = go.GROUPED_ADDEND_STATS["after"], mx_kernel = mxg.ADDEND_STATS["launches"])
LEN = [tuple(map(int, x.split("x"))) for x in os.environ.get("LENS", "1x512,1x1024,1x2048,2x2048").split(",")]
def cell(bs, L): a = STATS(); tr, cb = trainer(bs, L, int(os.environ.get("STEPS", 15))); tr.train(); b = STATS(); r = dict(cb.out(), products = {k: b[k] - a[k] for k in a}, losses = cb.loss); os.environ.get("SPLIT") == f"{bs}x{L}" and where(tr, f"P{L}"); return r
print("EXPERT PARAMS", collections.Counter(type(p).__name__ for n, p in m.named_parameters() if "expert" in n), flush = True)
for bs, L in LEN if on else ((1, 512),): part(f"rows{bs}x{L}_{EXP}", lambda: cell(bs, L))
print("GRAPHS", TAG, dict(torch._dynamo.utils.counters["stats"]), "breaks", {str(k)[:160]: v for k, v in collections.Counter(torch._dynamo.utils.counters["graph_break"]).most_common(6)}, flush = True)
print("ROCM", torch.__version__, torch.cuda.get_device_name() if on else None, flush = True)
print("DONE", TAG, "bad", BAD, flush = True); os._exit(bool(BAD))
