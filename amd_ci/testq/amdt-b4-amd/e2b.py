"""Gemma 4 E2B through FastModel as the AMD notebook trains it (rank 8): share of the LoRA output that arrives after the first updates, step time, peak, writing. e2b.py OUT.json [16bit|4bit] ; env MODEL, EXP"""
import collections, json, os, statistics as st, sys, time
OUT, BITS = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "16bit"); NAME = os.environ.get("MODEL", "unsloth/gemma-4-E2B-it"); EXP = os.environ.get("EXP", "")
import unsloth, torch, datasets, transformers, unsloth_zoo
from unsloth import FastModel as FM
from trl import SFTConfig, SFTTrainer
import torch.nn.functional as F
C = torch.cuda; G = 2**30; res = {"exp": EXP, "bits": BITS, "zoo": unsloth_zoo.__file__}
m, tok = FM.from_pretrained(NAME, dtype = None, max_seq_length = 2048, load_in_4bit = BITS == "4bit", full_finetuning = False)
m = FM.get_peft_model(m, finetune_vision_layers = False, finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True, r = 8, lora_alpha = 8, lora_dropout = 0, bias = "none", random_state = 3407)
tk = getattr(tok, "tokenizer", tok); rows = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.json"))); txt = "\n\n".join(f"User: {r['p']}\n\nAssistant: {r['a']}" for r in rows); ids = tk(txt, add_special_tokens = False)["input_ids"]
while len(ids) < 60000: ids = ids + ids
class CB(transformers.TrainerCallback):
    def __init__(s): s.t, s.loss, s.gn = [], [], []
    def on_step_begin(s, a, state, c, **k): C.synchronize(); s.b = time.perf_counter()
    def on_step_end(s, a, state, c, **k): C.synchronize(); s.t.append((time.perf_counter() - s.b) * 1e3)
    def on_log(s, a, state, c, logs = None, **k):
        if "loss" in logs: s.loss.append(round(float(logs["loss"]), 4)); s.gn.append(round(float(logs.get("grad_norm", 0)), 4))
def train(B, T, steps, lr = 2e-4):
    ds = datasets.Dataset.from_list([{"input_ids": (x := ids[i * T % 40000:][:T]), "labels": x, "attention_mask": [1] * T} for i in range(steps * B + B)]); cb = CB(); C.reset_peak_memory_stats()
    SFTTrainer(model = m, processing_class = tk, train_dataset = ds, args = SFTConfig(per_device_train_batch_size = B, max_steps = steps, learning_rate = lr, logging_steps = 1, output_dir = "o/t", report_to = "none", save_strategy = "no", max_length = T, seed = 3407, optim = "adamw_8bit", warmup_steps = 0, dataset_kwargs = {"skip_prepare_dataset": True}, remove_unused_columns = False), callbacks = [cb]).train(); return cb
L = [(n, l) for n, l in m.named_modules() if hasattr(l, "lora_A") and "default" in l.lora_A]
def share(shape, writing = False):
    """sum((y - base) D) / sum(D D) over all LoRA layers, D the LoRA output in float32, base the rounded base product"""
    S = collections.Counter(); dt = collections.Counter()
    def hook(l, a, y):
        x = a[0]; on = l.lora_B["default"].weight; dt[str(x.dtype)] += 1
        with torch.no_grad(), torch.autocast("cuda", enabled = False):
            b = l.base_layer(x.to(torch.bfloat16)); D = l.scaling["default"] * (x.float() @ l.lora_A["default"].weight.float().t()) @ on.float().t(); q = "ALL" ; S["n"] += float(((y.float() - b.float()) * D).double().sum()); S["d"] += float(D.double().square().sum()); S["base"] += float(b.double().square().sum()); S["count"] += 1
    H = [l.register_forward_hook(hook) for _, l in L]; x = torch.tensor(ids[:shape[0] * shape[1]], device = "cuda").view(shape)
    try:
        with torch.compiler.set_stance("force_eager"):
            if writing:
                FM.for_inference(m)
                with torch.inference_mode(): m(input_ids = x, use_cache = False)
            else: FM.for_training(m); m(input_ids = x, labels = x)
    finally: [h.remove() for h in H]; FM.for_training(m)
    return dict(share = round(S["n"] / max(S["d"], 1e-30), 4), lora_of_base = round((S["d"] / S["base"]) ** .5, 6), layers = S["count"], inputs = dict(dt))
def writing(B):
    FM.for_inference(m); x = torch.tensor(ids[:B * 64], device = "cuda").view(B, 64)
    def go(k): C.synchronize(); s = time.perf_counter(); o = m.generate(input_ids = x, attention_mask = torch.ones_like(x), max_new_tokens = k, min_new_tokens = k, do_sample = False); C.synchronize(); return time.perf_counter() - s, o
    go(72); go(72); t = [(go(136)[0] - go(8)[0]) / 128 * 1e3 for _ in range(3)]; FM.for_training(m); return round(st.median(t), 2), round(min(t), 2), round(max(t), 2)
def say(k, v): res[k] = v; print("E2B", EXP, BITS, k, v, flush = True); json.dump(res, open(OUT, "w"))
FAST = bool(os.environ.get("FAST"))
for n in (1,) if FAST else (1, 1, 4):
    cb = train(1, 512, int(os.environ.get("QUICK") or n)); k = len([q for q in res if q.startswith("after")]) + 1
    if os.environ.get("QUICK"): print("QUICK OK", EXP, unsloth.__version__, "loss", cb.loss, "gn", cb.gn, flush = True); os._exit(0)
    if FAST: say(f"after{k}", dict(train = share((1, 512)), loss = cb.loss)); continue
    say(f"after{k}", dict(train = share((1, 512)), write1 = share((1, 1), True), write4 = share((4, 1), True), loss = cb.loss, gn = cb.gn))
for B, T in ((1, 512), (1, 2048)) if FAST else ((1, 512), (1, 2048), (4, 512)):
    cb = train(B, T, 20); v = cb.t[4:]; say(f"{B}x{T}", dict(ms = (round(st.median(v), 1), round(min(v), 1), round(max(v), 1)), peak = round(C.max_memory_allocated() / G, 3), loss = cb.loss[-3:], gn = cb.gn[-2:]))
for B in () if FAST else (1, 4): say(f"write {B}", writing(B))
