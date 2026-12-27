"""Gemma 4 E2B, LoRA rank 8, STEPS steps: loss, share of the LoRA per layer, LoRA weights at the end. b60.py OUT.json old|new|ref 4bit|8bit|int8
ref: base product and LoRA in float32, rounded to bfloat16 once, at the end of the layer."""
import json, os, sys
OUT, MODE, BITS = sys.argv[1:4]; STEPS = int(os.environ.get("STEPS", 60)); TOK = int(os.environ.get("TOK", 512)); NAME = os.environ.get("MODEL", "unsloth/gemma-4-E2B-it")
os.environ["UNSLOTH_BNB_NF4_LINEAR"] = "0" if MODE == "old" else os.environ.get("NEWV", "auto")
if MODE == "ref": os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
import unsloth, torch, datasets, transformers, types
from unsloth import FastModel as FM
from trl import SFTConfig, SFTTrainer
from unsloth.kernels import utils as U, bnb_override as BO
import bitsandbytes as bnb
C = torch.cuda; res = {"mode": MODE, "bits": BITS, "lora_add": hasattr(bnb.nn.Linear4bit, "_unsloth_lora_add")}
m, tok = FM.from_pretrained(NAME, dtype = None, max_seq_length = 2048, load_in_4bit = BITS == "4bit", load_in_8bit = {"8bit": True, "int8": "int8"}.get(BITS, False), full_finetuning = False)
m = FM.get_peft_model(m, finetune_vision_layers = False, finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True, r = 8, lora_alpha = 8, lora_dropout = 0, bias = "none", random_state = 3407, use_gradient_checkpointing = False if MODE == "ref" else "unsloth")
tk = getattr(tok, "tokenizer", tok); rows = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rows.json"))); ids = tk("\n\n".join(f"User: {r['p']}\n\nAssistant: {r['a']}" for r in rows), add_special_tokens = False)["input_ids"]; n0 = len(ids)
while len(ids) < 60000: ids = ids + ids
L = [(n, l) for n, l in m.named_modules() if hasattr(l, "lora_A") and "default" in l.lora_A]
def dense(b):
    w = b.weight
    if type(b).__name__.startswith("Linear4bit") is False and getattr(w, "quant_state", None) is None and BITS == "4bit": return w.float()   # left out of 4-bit
    if BITS == "4bit": return U.fast_dequantize(w, w.quant_state, dtype = torch.float32).float()
    cb, scb = (w.CB if getattr(w, "CB", None) is not None else b.state.CB if b.state.CB is not None else w.data), (w.SCB if getattr(w, "SCB", None) is not None else b.state.SCB)
    return cb.float() * scb.float().view(-1, 1).to(cb.device) / 127
if MODE == "ref":
    class Exact(torch.autograd.Function):   # keeps x only: no dense float32 base in the graph
        @staticmethod
        def forward(ctx, x, A, B, l):
            ctx.save_for_backward(x, A, B); ctx.l = l
            with torch.autocast("cuda", enabled = False):
                f = x.float(); y = f @ dense(l.base_layer).t()
                if l.base_layer.bias is not None: y = y + l.base_layer.bias.float()
                return (y + l.scaling["default"] * (f @ A.float().t()) @ B.float().t()).to(torch.bfloat16)
        @staticmethod
        def backward(ctx, g):
            x, A, B = ctx.saved_tensors; l = ctx.l; s = l.scaling["default"]
            with torch.autocast("cuda", enabled = False):
                g, f, A_, B_ = g.float(), x.float(), A.float(), B.float(); gb = s * (g @ B_); r = lambda t: t.reshape(-1, t.shape[-1])
                return ((g @ dense(l.base_layer) + gb @ A_).to(x.dtype) if ctx.needs_input_grad[0] else None), (r(gb).t() @ r(f)).to(A.dtype), (s * (r(g).t() @ r(f @ A_.t()))).to(B.dtype), None
    def fwd(self, x, *a, **k): return Exact.apply(x, self.lora_A["default"].weight, self.lora_B["default"].weight, self)
    for _, l in L: l.forward = types.MethodType(fwd, l)
start = {n: l.lora_A["default"].weight.detach().float().cpu().clone() for n, l in L}; losses, gn = [], []
class CB(transformers.TrainerCallback):
    def on_log(s, a, st, c, logs = None, **k):
        if "loss" in logs: losses.append(round(float(logs["loss"]), 5)); gn.append(round(float(logs.get("grad_norm", 0)), 4))
def shares():
    out = {}
    def hook(n):
        def h(l, a, y):
            x = a[0]
            with torch.no_grad(), torch.autocast("cuda", enabled = False):
                f = x.float(); b = l.base_layer(x.to(torch.bfloat16)).double(); d = (l.scaling["default"] * (f @ l.lora_A["default"].weight.float().t()) @ l.lora_B["default"].weight.float().t()).double()
                out[n] = (float(((y.double() - b) * d).sum() / d.square().sum().clamp_min(1e-300)), float((d.square().sum() / b.square().sum()) ** .5))
        return h
    H = [l.register_forward_hook(hook(n)) for n, l in L]; x = torch.tensor(ids[:TOK], device = "cuda").view(1, TOK)
    try:
        with torch.compiler.set_stance("force_eager"): FM.for_training(m); m(input_ids = x, labels = x)
    finally: [h.remove() for h in H]
    return out
def train(steps, at):
    ds = datasets.Dataset.from_list([{"input_ids": (x := ids[(at + i) * 512 % (n0 - 512):][:512]), "labels": x, "attention_mask": [1] * 512} for i in range(steps + 1)])
    t = SFTTrainer(model = m, processing_class = tk, train_dataset = ds, callbacks = [CB()], args = SFTConfig(per_device_train_batch_size = 1, max_steps = steps, learning_rate = 2e-4, lr_scheduler_type = "constant", warmup_steps = 0, weight_decay = 0.0, logging_steps = 1, output_dir = "o/b60", report_to = "none", save_strategy = "no", max_length = 512, seed = 0, optim = "adamw_torch", dataset_kwargs = {"skip_prepare_dataset": True}))
    t._get_train_sampler = lambda *a, **k: torch.utils.data.SequentialSampler(t.train_dataset); t.train()
import statistics as st
train(1, 0); s = shares(); v = sorted(a for a, b in s.values()); res["after 1"] = dict(min = round(v[0], 3), median = round(st.median(v), 3), max = round(v[-1], 3), under_half = sum(x < .5 for x in v), layers = len(v), size = round(st.median(b for a, b in s.values()), 6)); from unsloth.kernels import int8_lora as I8; print("BASE", type(L[0][1].base_layer).__name__, "int8 base layers", sum("_unsloth_fp8_lora" in l.base_layer.__dict__ for _, l in L), {k: v for k, v in I8.INT8_LORA_STATS.items() if v}); print("B60", MODE, BITS, res["lora_add"], "after 1 step", res["after 1"], flush = True)
if BITS == "4bit" or os.environ.get("ALL"):
    train(STEPS - 1, 1); res["loss"], res["gn"] = losses, gn; s = shares(); v = sorted(a for a, b in s.values()); res["after all"] = dict(min = round(v[0], 3), median = round(st.median(v), 3), max = round(v[-1], 3), under_half = sum(x < .5 for x in v), size = round(st.median(b for a, b in s.values()), 6))
    torch.save({"start": start, "A": {n: l.lora_A["default"].weight.detach().float().cpu() for n, l in L}, "B": {n: l.lora_B["default"].weight.detach().float().cpu() for n, l in L}}, OUT.replace(".json", ".pt")); print("B60", MODE, BITS, "after", len(losses), res["after all"], "loss", losses[:3], losses[-3:], "peak", round(C.max_memory_allocated() / 2**30, 2), flush = True)
res["shares after 1"] = s if BITS != "4bit" else None; json.dump(res, open(OUT, "w"))
