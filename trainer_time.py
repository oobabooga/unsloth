"""Step time as a Trainer user gets it: SFTTrainer.train(), so its first step picks the base (int8, 16-bit or 4-bit) and
4-bit decodes are cached. python trainer_time.py 4bit|bf16 [dropout] images8|images2|text ; off = UNSLOTH_LORA_FIRST_PEFT=0.
T_PATH = which path a run really takes, T_ARM = one train(), T_RESULT = new against off (off2 = the same as off: noise)"""
import os, sys, time, collections, gc, statistics as st
argv = sys.argv; sys.argv = ["x", "none"]
H = os.path.dirname(os.path.abspath(__file__)); k = {"__name__": "kit"}
exec(compile(open(os.path.join(H, "lora_first.py")).read().split("a = sys.argv\n")[0], "lora_first.py", "exec"), k)
import torch
from datasets import Dataset  # noqa: F401
from trl import SFTConfig, SFTTrainer
from unsloth.kernels import dequant_cache as DC
from unsloth.models import float8_training as F8
FL, out, TINY = k["FL"], k["out"], k["TINY"]
bits, drop, what = argv[1], "dropout" in argv, argv[-1]; n_rows = {"images8": 8, "images2": 2, "text": 2}[what]
STEPS, SKIP = (4, 2) if TINY else (18, 7); DEV = torch.device("cuda", 0)
model, tok = k["build"](bits, dropout=0.05 if drop else 0.0); data = k["rows"]("test[:8]")
Coll = k["UnslothVisionDataCollator"]
if what == "text":
    ids = torch.randint(1000, 1100 if TINY else 9000, (2, 32 if TINY else 1024)); batch = dict(input_ids=ids, labels=ids.clone(), attention_mask=torch.ones_like(ids))
else: batch = dict(Coll(model, tok)(data[:n_rows]))
class Same(Coll):  # every step gets the same batch, so arms differ only in the route
    def __call__(self, examples): return {q: (v.clone() if hasattr(v, "clone") else v) for q, v in batch.items()}
NS = k["NoSync"](); NS.install()
tokens = int(batch["input_ids"].numel()); hidden = F8._model_hidden_size(model)
floor = F8.int8_lora_auto_min_tokens(hidden, F8._multiprocessor_count(DEV), DEV)
LAYERS = [(q, m) for q, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]

def path():
    c = collections.Counter()
    for q, m in LAYERS:
        d = m.base_layer.__dict__; h = d.get("_unsloth_fused_lora_forward")
        base = "int8" if "_unsloth_fp8_lora" in d else ("4bit" if hasattr(m.base_layer.weight, "quant_state") else "16bit")
        c["%s %s, %s" % ("vision" if "visual" in q else "text", base, "LoRA first" if h is FL.lora_first_peft_forward else ("int8 route of main" if h is not None else "PEFT order"))] += 1
    return dict(c)

PEAK = {}
from unsloth_zoo import peft_utils as PU
def train(arm):  # ...N = without the repeated reads of the image lengths (R21r), ...P = without the gradient of the raw pixels (R22a)
    NS.on = "N" in arm; PU._VISION_PIXEL_GRAD[0] = "P" not in arm; n0 = NS.saved
    k["FastVisionModel"].for_training(model); os.environ["UNSLOTH_LORA_FIRST_PEFT"] = "0" if arm.startswith("off") else "4bit" if arm.startswith("new4") else "1"; FL.enable_lora_first_peft_forward(model)
    cfg = SFTConfig(per_device_train_batch_size=n_rows, gradient_accumulation_steps=1, warmup_steps=0, max_steps=STEPS, learning_rate=1e-6, logging_steps=1000, optim="adamw_torch", weight_decay=0.0, seed=1, data_seed=1, output_dir="tt_out", report_to="none", save_strategy="no", remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, max_length=2048, bf16=True, fp16=False)
    tr = SFTTrainer(model=model, processing_class=tok, data_collator=Same(model, tok), train_dataset=data * (n_rows * STEPS // len(data) + 1), args=cfg)
    marks, info, inner = [], {}, tr.training_step
    def timed(*a, **kw):  # one line per step, no callback: a user callback would switch the 4-bit decode cache off
        torch.cuda.synchronize(); marks.append(time.perf_counter())
        if len(marks) == 3: info["path"] = path(); FL.LORA_FIRST_PEFT_STATS.clear(); info["hits"] = DC.STATS["hits"]; torch.cuda.reset_peak_memory_stats()
        return inner(*a, **kw)
    tr.training_step = timed; r = tr.train(); info["cached_hits"] = DC.STATS["hits"] - info.pop("hits", 0)
    d = [b - a for a, b in zip(marks, marks[1:])][SKIP - 1:]; ms = 1e3 * st.median(d)
    PEAK[arm] = max(PEAK.get(arm, 0), torch.cuda.max_memory_allocated() >> 20)
    out("T_ARM", bits=bits, dropout=drop, batch=what, arm=arm, ms=round(ms, 2), spread=[round(1e3 * min(d), 1), round(1e3 * max(d), 1)], steps=len(marks), loss=round(r.training_loss, 5), reads_saved=NS.saved - n0, eager_new_route=FL.LORA_FIRST_PEFT_STATS["fused"], peak_mib=torch.cuda.max_memory_allocated() >> 20, reserved_mib=torch.cuda.max_memory_reserved() >> 20, **info)
    del tr; gc.collect(); torch.cuda.empty_cache(); return ms, info["path"]

train("off"); train("new")  # compile, and the Trainer's choice of the base
if what == "text": order = ["off", "new"] + (["new4"] if bits == "4bit" else []) + ["off2"]
else: order = ["off", "new"] + (["new4"] if bits == "4bit" else ["newN"]) + ["offN", "offP", "offNP", "off2"]  # new4 = only the 4-bit layers take the new route
order = order if TINY else order + order[::-1]
if os.environ.get("LONG") == "1": order += order
T, P = {}, {}
for a in order: ms, P[a] = train(a); T.setdefault(a, []).append(ms)
ref = st.median(T["off"] + T["off2"])
out("T_PATH", bits=bits, dropout=drop, batch=what, tokens=tokens, floor=floor, below_floor=tokens < floor, main=P["off"], new=P["new"], differs=P["off"] != P["new"])
out("T_RESULT", bits=bits, dropout=drop, batch=what, off_ms=round(ref, 2), new_ms=round(st.median(T["new"]), 2), new_vs_off=round(st.median(T["new"]) / ref, 4), noise=[round(t / ref, 4) for t in T["off"] + T["off2"]], peak_mib=PEAK, med={a: round(st.median(v) / ref, 4) for a, v in T.items()}, runs={a: [round(t, 1) for t in v] for a, v in T.items()})
if what != "text":  # which code ran, and the loss of one step in each way
    from torch.profiler import profile, ProfilerActivity as A
    os.environ["UNSLOTH_LORA_FIRST_PEFT"] = "0"; FL.enable_lora_first_peft_forward(model)
    for arm in ("off", "off", "offN", "offP", "offNP"):
        NS.on = "N" in arm; PU._VISION_PIXEL_GRAD[0] = "P" not in arm; model.zero_grad(set_to_none=True); torch.manual_seed(0)
        with profile(activities=[A.CPU]) as p:
            with torch.autocast("cuda", torch.bfloat16): loss = model(**{q: (v.to(DEV) if hasattr(v, "to") else v) for q, v in batch.items()}).loss
            loss.backward()
        g = [q.grad.float().clone() for q in model.parameters() if q.grad is not None]; g0 = g if arm == "off" and "g0" not in globals() else g0
        out("T_SAME", bits=bits, dropout=drop, batch=what, arm=arm, loss=float(loss), tensors=len(g), worst_rel=max(float((x - y).norm() / (y.norm() + 1e-30)) for x, y in zip(g, g0)), convolution_backward=sum(e.count for e in p.key_averages() if e.key == "aten::convolution_backward"))
sys.stdout.flush(); os._exit(0)
