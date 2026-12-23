"""Does rounding a small LoRA away matter in GRPO? The sampler answers with the LoRA merged into bf16 weights, the trainer keeps it apart.
grpo_rounding.py ARM SEED STEPS; ARM = nearest | random | apart (the sampler uses the LoRA as the trainer does).
Before each generation the LoRA is merged into the bf16 weights in place, after it the stored weights are put back. Public model and dataset only."""
import json, os, re, sys, time, zlib
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
ARM, SEED, STEPS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); LOOK = (1, 2, 5, 10, 25, 50, 75, 99); MODEL = os.environ.get("G_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"); DEV = "cuda" if torch.cuda.is_available() else "cpu"
assert DEV == "cuda" or os.environ.get("CPU_OK"), "no GPU"
def out(tag, **k): print(tag, json.dumps({"arm": ARM, "seed": SEED, **k}), flush=True)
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
        restore(old); r["kept_" + how] = round(sum(kept) / max(len(kept), 1), 3); r["worst_" + how] = round(min(kept or [0]), 3)
    out("KLROW", step=step[0], layers=len(LAYERS), lora_over_weight_pct=round(100 * sum(size) / max(len(size), 1), 4), **r)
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
