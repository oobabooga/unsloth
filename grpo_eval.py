"""Does rounding a small LoRA away matter in GRPO? The sampler answers with the LoRA merged into bf16 weights, the trainer keeps it apart.
grpo_eval.py ARM SEED STEPS TRAINER; ARM = nearest | random | apart (the sampler uses the LoRA as the trainer does), base = no training, only the test.
TRAINER = peft (PEFT adds the LoRA output to the layer output in bf16) | once (base and LoRA are summed exactly and rounded once, as a GEMM that accumulates onto the LoRA does).
After training, every model answers the same 300 held-out GSM8K test problems, greedy, merged and computed in float32, so the LoRA is shown in full.
Before each generation the LoRA is merged into the bf16 weights in place, after it the stored weights are put back. Public model and dataset only."""
import json, os, re, sys, time, types, zlib
import torch, torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
ARM, SEED, STEPS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); HOW = sys.argv[4]; LOOK = (25, 99); MODEL = os.environ.get("G_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"); DEV = "cuda" if torch.cuda.is_available() else "cpu"
assert DEV == "cuda" or os.environ.get("CPU_OK"), "no GPU"
def out(tag, **k): print(tag, json.dumps({"arm": ARM, "trainer": HOW, "seed": SEED, **k}), flush=True)
tok = AutoTokenizer.from_pretrained(MODEL); torch.manual_seed(SEED)
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV)
R = int(os.environ.get("G_RANK", "16")); model = get_peft_model(base, LoraConfig(r=R, lora_alpha=R, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
SYS = "Solve the problem step by step. End with one line: #### <number>"
rows = lambda split, n, s: load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=s).select(range(n)); chat = lambda q: [{"role": "system", "content": SYS}, {"role": "user", "content": q}]
D = rows("train", 400, 0).map(lambda x: {"prompt": chat(x["question"]), "answer": x["answer"].split("####")[1].strip().replace(",", "")}, remove_columns=["question"])
def right(completions, answer, **k):
    if os.environ.get("G_FAKE_REWARD"): return [float(zlib.crc32(c[0]["content"].encode()) % 7) for c in completions]
    o = []
    for c, a in zip(completions, answer):
        m = re.findall(r"####\s*\$?(-?[\d,\.]+)", c[0]["content"]); v = m[-1].replace(",", "").rstrip(".") if m else None
        try: ok = v is not None and float(v) == float(a)
        except ValueError: ok = False
        o.append(2.0 if ok else 0.2 if m else 0.0)
    return o
LAYERS = [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]; step = [0]; looked = set()
IDS = []
def texts():
    for q in rows("test", 8, 1):
        p = tok.apply_chat_template(chat(q["question"]), tokenize=False, add_generation_prompt=True); IDS.append(tok(p + q["answer"], return_tensors="pt", add_special_tokens=False).input_ids.to(DEV))
def delta(m): return (m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()) * m.scaling["default"]
def rounded(x, how, n):
    if how == "nearest": return x.to(torch.bfloat16)
    g = torch.Generator(x.device).manual_seed(zlib.crc32(n.encode())); r = torch.randint(0, 65536, x.shape, dtype=torch.int32, device=x.device, generator=g)  # one fixed noise per layer
    return ((x.view(torch.int32) + r) & -65536).view(torch.float32).to(torch.bfloat16)
@torch.no_grad()
def merge(how):
    old, kept, size = [], [], []
    for n, m in LAYERS:
        W = m.base_layer.weight.data; old.append(W.clone()); d = delta(m); W.copy_(rounded(W.float() + d, how, n)); s = (d * d).sum()
        if s > 0: kept.append((((W.float() - old[-1].float()) * d).sum() / s).item()); size.append((s.sqrt() / old[-1].float().norm()).item())
    return old, kept, size
@torch.no_grad()
def restore(old):
    for (_, m), w in zip(LAYERS, old): m.base_layer.weight.data.copy_(w)
@torch.no_grad()
def logp():
    was = model.training; model.eval(); o = []
    with torch.autocast(DEV, torch.bfloat16):
        for i in IDS: o.append(model(input_ids=i).logits[0].float().log_softmax(-1))
    model.train(was); return torch.cat(o)
kl = lambda a, b: (a.exp() * (a - b)).sum(-1).clamp(min=0).mean().item()
def look():
    looked.add(step[0]); IDS or texts(); T = logp(); r = {"kl_same_twice": kl(T, logp())}
    with model.disable_adapter(): r["kl_base"] = kl(T, logp())
    for how in ("nearest", "random"):
        old, kept, size = merge(how)
        with model.disable_adapter(): r["kl_" + how] = kl(T, logp())
        restore(old); r["kept_" + how] = round(sum(kept) / max(len(kept), 1), 3); r["worst_" + how] = round(min(kept or [0]), 3); r["best_" + how] = round(max(kept or [0]), 3)
    out("KLROW", step=step[0], layers=len(LAYERS), lora_over_weight_pct=round(100 * sum(size) / max(len(size), 1), 4), **r)
@torch.no_grad()
def once_value(x, w, bias, l):
    """base + LoRA with one rounding at the end."""
    with torch.autocast(DEV, enabled=False): return (F.linear(x.float(), w, None if bias is None else bias.float()) + l.float()).to(torch.bfloat16)
def patch_once():
    for n, m in LAYERS:
        old = m.forward; m.__dict__["w32"] = m.base_layer.weight.data.float()  # the stored weights never change
        def f(s, x, *a, old=old, **k):
            if s.disable_adapters: return old(x, *a, **k)
            b = s.base_layer(x); A_ = s.lora_A["default"]; l = s.lora_B["default"](A_(x.to(A_.weight.dtype))) * s.scaling["default"]; t = b + l.to(b.dtype)
            return t + (once_value(x, s.w32, s.base_layer.bias, l) - t).detach()  # the value rounded once, the usual gradients
        m.forward = types.MethodType(f, m)
@torch.no_grad()
def addition():
    """How much of the LoRA output is left after it was added to the layer output, per layer, on real activations: 1 = all, 0 = none."""
    seen = {}; hooks = [m.base_layer.register_forward_pre_hook(lambda _, a, n=n: seen.setdefault(n, a[0].detach()[0])) for n, m in LAYERS]
    with torch.autocast(DEV, torch.bfloat16): IDS or texts(); model(input_ids=IDS[0])
    [h.remove() for h in hooks]; R1, R2, size = {}, {}, {}
    for n, m in LAYERS:
        x = seen[n].to(torch.bfloat16); d = x.float() @ delta(m).T; e = F.linear(x.float(), m.base_layer.weight.float(), None if m.base_layer.bias is None else m.base_layer.bias.float()); b = e.to(torch.bfloat16); dd = (d * d).sum()
        if dd == 0: continue
        R1[n] = (((b + d.to(torch.bfloat16)).float() - b.float()) * d).sum().item() / dd.item(); R2[n] = (((e + d).to(torch.bfloat16).float() - e) * d).sum().item() / dd.item(); size[n] = (d.norm() / e.norm()).item()
    if not R1: return
    k = next((n for n in R1 if n.endswith("layers.14.self_attn.q_proj")), next(iter(R1))); mean = lambda v: round(sum(v) / len(v), 3)
    out("ADDROW", layers=len(R1), lora_output_over_base_output_pct=round(100 * mean([v * 1000 for v in size.values()]) / 1000, 4), added_in_bf16_mean=mean(list(R1.values())), added_in_bf16_worst=round(min(R1.values()), 3), added_in_bf16_best=round(max(R1.values()), 3), summed_once_mean=mean(list(R2.values())), one_layer=k, one_layer_added_in_bf16=round(R1[k], 3), one_layer_summed_once=round(R2[k], 3), one_layer_size_pct=round(100 * size[k], 4))
def exam(m, tag):
    n = int(os.environ.get("G_EXAM", "300")); Q = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=1).select(range(8, 8 + n)); m = m.float().eval(); m.config.use_cache = True; tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
    P = [tok.apply_chat_template(chat(q), tokenize=False, add_generation_prompt=True) for q in Q["question"]]; G = [a.split("####")[1].strip().replace(",", "") for a in Q["answer"]]; order = sorted(range(n), key=lambda i: len(P[i])); ok, last, form, long, t = [0] * n, [0] * n, 0, 0, time.time(); L_ = int(os.environ.get("G_ELEN", "400"))
    num = lambda v: float(v.replace(",", "").rstrip("."))
    with torch.no_grad(), torch.autocast(DEV, enabled=False):
        assert next(m.parameters()).dtype == torch.float32
        for i in range(0, n, 50):
            j = order[i:i + 50]; x = tok([P[k] for k in j], return_tensors="pt", padding=True, add_special_tokens=False).to(DEV); y = m.generate(**x, max_new_tokens=L_, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)[:, x.input_ids.shape[1]:]
            for k, row in zip(j, y):
                s = tok.decode(row, skip_special_tokens=True); a = re.findall(r"####\s*\$?(-?[\d,\.]*\d)", s); b = re.findall(r"-?\d[\d,]*(?:\.\d+)?", s); form += bool(a); long += int((row != tok.pad_token_id).sum()) >= L_
                try: ok[k] = int(bool(a) and num(a[-1]) == float(G[k])); last[k] = int(bool(b) and num(b[-1]) == float(G[k]))
                except ValueError: pass
    out("EXAM", model=tag, problems=n, correct=sum(ok), last_number_correct=sum(last), wrote_the_format=form, cut_at_limit=long, seconds=round(time.time() - t), which="".join(map(str, ok)))
if ARM == "base": exam(base, "base"); exam(base, "base again"); sys.exit(0)
if HOW == "once": patch_once()
plain = model.generate; merges = [0]
def generate(*a, **k):
    if step[0] in LOOK and step[0] not in looked: look()
    if ARM == "apart": return plain(*a, **k)
    old, _, _ = merge(ARM); merges[0] += 1
    try:
        with model.disable_adapter(): return plain(*a, **k)
    finally: restore(old)
model.generate = generate
class C(TrainerCallback):
    def on_step_begin(s, a, st, c, **k): step[0] = st.global_step
    def on_log(s, a, st, c, logs=None, **k): out("LOGROW", step=st.global_step, **{k: round(v, 6) for k, v in (logs or {}).items() if isinstance(v, (int, float)) and k in ("reward", "reward_std", "loss", "grad_norm", "completions/mean_length", "step_time")})
N = int(os.environ.get("G_LEN", "300"))
A = GRPOConfig(output_dir="out_" + ARM, learning_rate=float(os.environ.get("G_LR", "5e-6")), warmup_steps=max(1, STEPS // 10), lr_scheduler_type="constant_with_warmup", logging_steps=1, per_device_train_batch_size=int(os.environ.get("G_GEN", "8")), num_generations=int(os.environ.get("G_GEN", "8")), max_completion_length=N, max_steps=STEPS, save_strategy="no", report_to="none", disable_tqdm=True, max_grad_norm=1.0, seed=SEED, temperature=1.0, bf16=True, gradient_checkpointing=False, use_cpu=DEV == "cpu")
sum0 = sum(m.base_layer.weight.data.float().sum().item() for _, m in LAYERS); T = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[right], args=A, train_dataset=D, callbacks=[C()]); assert T.model.generate is generate or T.model is not model; t = time.time(); T.train()
out("DONE", seconds=round(time.time() - t), merges=merges[0], base_weights_unchanged=sum0 == sum(m.base_layer.weight.data.float().sum().item() for _, m in LAYERS), torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu")
addition(); keep = os.environ.get("G_KEEP"); keep and model.save_pretrained(f"{keep}/adapter_{HOW}_{ARM}_{SEED}")
for _, m in LAYERS: [m.__dict__.pop(k, None) for k in ("forward", "w32")]
exam(model.float().merge_and_unload(), "trained")
