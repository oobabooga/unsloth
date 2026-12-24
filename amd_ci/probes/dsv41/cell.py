"""One status cell group: load one format, run one step kind, print facts. python cell.py --path P --fmt F --do sft,packed,save --out J"""
import argparse, collections, gc, json, os, sys, time, traceback
ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True); ap.add_argument("--fmt", required=True)
ap.add_argument("--do", default="sft"); ap.add_argument("--out", required=True)
ap.add_argument("--seq", type=int, default=512); ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--offload", type=int, default=0); ap.add_argument("--experts-lora", type=int, default=0)
ap.add_argument("--work", default="work")
a = ap.parse_args()
R = {"fmt": a.fmt, "do": a.do, "offload": a.offload, "cells": {}}
def dump(): json.dump(R, open(a.out, "w"), indent=1, default=str)
import unsloth, torch; torch.set_num_threads(int(os.environ.get("FDS_THREADS", torch.get_num_threads())))
from unsloth import FastLanguageModel
import unsloth_zoo, transformers, trl, topkfix; topkfix.apply()
R["env"] = dict(torch=torch.__version__, tf=transformers.__version__, trl=trl.__version__, core=unsloth.__file__, zoo=unsloth_zoo.__file__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
CUDA = torch.cuda.is_available()
bf = CUDA and unsloth.is_bfloat16_supported()
KW = {"release": {}, "bf16": {"env": {"UNSLOTH_DSV41_FP4_EXPERTS": "bf16"}}, "4bit": {"load_in_4bit": True},
      "8bit": {"load_in_8bit": True}, "fp8": {"load_in_fp8": True}, "nvfp4": {"load_in_nvfp4": True}, "mxfp4": {"load_in_mxfp4": True},
      "gguf": {"gguf_packed": True}}[a.fmt]
KW = dict(KW); os.environ.update(KW.pop("env", {}))
if a.offload: KW["offload_layers"] = a.offload
def cell(name, fn):
    t = time.time()
    if CUDA: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    try:
        out = fn(); st = "ok"
    except BaseException as e:
        out = f"{type(e).__name__}: {str(e)[:900]}"; st = "FAIL"; traceback.print_exc()
    R["cells"][name] = {"status": st, "s": round(time.time() - t, 1), "out": out,
                        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if CUDA else None}
    print("CELL", name, json.dumps(R["cells"][name], default=str)[:1500], flush=True); dump()
    return st == "ok"
M = {}
CACHE_STEPS = [0]
try:
    from unsloth.models.deepseek_v41 import decode_cache as _dc
    _end = _dc.DeepseekV41Cache.end_step
    def _counted(self, *x, **k):
        CACHE_STEPS[0] += 1; return _end(self, *x, **k)
    _dc.DeepseekV41Cache.end_step = _counted
except ImportError: pass
import atexit; atexit.register(lambda: print("CACHE_STEPS", CACHE_STEPS[0], flush=True))
def load():
    kw = dict(max_seq_length=a.seq, load_in_4bit=False); kw.update(KW)
    p = a.path
    if a.fmt == "gguf":
        f = sorted(x for x in os.listdir(p) if x.endswith(".gguf"))[0]; kw["gguf_file"] = f
    M["model"], M["tok"] = FastLanguageModel.from_pretrained(p, **kw)
    h = getattr(getattr(M["model"], "model", None), "ngram_hash", None); V = M["model"].config.get_text_config().vocab_size
    if h is not None and h.bound and len(h._token_map) < V: h.bind_token_map([*h._token_map.tolist(), *[0] * (V - len(h._token_map))]); print("TOKEN MAP padded to", V, flush=True)  # the tiny tokenizer has 508 of 512 ids; a sampled 510 would fault
    m = M["model"]; c = collections.Counter()
    for n, q in m.named_parameters():
        n2 = ".".join("N" if s.isdigit() else s for s in n.split("."))
        c[(n2.replace("model.layers.N.", ""), type(q).__name__, str(q.dtype), getattr(q, "packed_format", None))] += 1
    R["params"] = [[*k, v] for k, v in c.items()]
    R["attn"] = getattr(m.config, "_attn_implementation", None); R["compile_disable"] = os.environ.get("UNSLOTH_COMPILE_DISABLE")
    R["experts_impl"] = getattr(m.config, "_experts_implementation", None)
    R["classes"] = sorted({f"{type(x).__module__}.{type(x).__name__}" for x in m.modules() if "roj" in str(type(x)) or "inear" in type(x).__name__ or "xperts" in type(x).__name__})
    R["mem_after_load_gb"] = torch.cuda.memory_allocated() / 1e9 if CUDA else None
    return "loaded"
def peft():
    kw = dict(r=8, lora_alpha=8, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407)
    if a.experts_lora: kw["target_parameters"] = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    M["model"] = FastLanguageModel.get_peft_model(M["model"], **kw)
    c = collections.Counter(".".join(s for s in n.split(".lora_A")[0].split(".") if not s.isdigit())[-60:] for n, q in M["model"].named_parameters() if ".lora_A" in n)
    return dict(c)
TXT = ["The history of mathematics deals with the origin of discoveries. " * 6, "Paris is the capital of France and has many museums. " * 14,
       "In computer science a hash table maps keys to values. " * 3, "Water boils at one hundred degrees at sea level. " * 9] * 8
def stats():
    from unsloth.models.deepseek_v41 import modeling as D
    s = {k: v for k, v in D.DSV41_STATS.items() if v}; [D.DSV41_STATS.__setitem__(k, 0) for k in s]
    return s
def hist(tr):
    L = [h["loss"] for h in tr.state.log_history if "loss" in h]
    g = [h.get("grad_norm") for h in tr.state.log_history if "loss" in h]
    bad = [n for n, p in M["model"].named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    return dict(loss=L, grad_norm=g, nonfinite=bad[:3], stats=stats(), s=tr.state.log_history[-1].get("train_runtime"))
def args(cls, **k):
    base = dict(output_dir=a.work, per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=a.steps, warmup_steps=0,
                learning_rate=1e-4, logging_steps=1, report_to="none", save_strategy="no", seed=3407, optim="adamw_torch",
                bf16=bool(bf), fp16=bool(CUDA and not bf)); base.update(k); return cls(**base)
def sft(packed):
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig
    ds = Dataset.from_dict({"text": TXT})
    k = dict(max_length=a.seq, dataset_text_field="text", packing=packed)
    if not packed: k["padding_free"] = False
    tr = SFTTrainer(model=M["model"], processing_class=M["tok"], train_dataset=ds, args=args(SFTConfig, **k)); tr.train()
    r = hist(tr); r["collator"] = type(tr.data_collator).__name__; return r
def dpo():
    from datasets import Dataset
    from trl import DPOTrainer, DPOConfig
    ds = Dataset.from_dict({"prompt": ["Say hi. "] * 8, "chosen": [t[:200] for t in TXT[:8]], "rejected": ["No. " * 20] * 8})
    tr = DPOTrainer(model=M["model"], ref_model=None, processing_class=M["tok"], train_dataset=ds, args=args(DPOConfig, max_length=a.seq, per_device_train_batch_size=1)); tr.train(); return hist(tr)
def grpo():
    from datasets import Dataset
    from trl import GRPOTrainer, GRPOConfig
    ds = Dataset.from_dict({"prompt": ["Count to five: ", "Name a color: "] * 4})
    T = {"gen": 0.0}; g0 = M["model"].generate
    def rew(completions, **k): return [float(i % 2) for i in range(len(completions))]  # always differs inside a pair: equal rewards give a zero gradient
    tr = GRPOTrainer(model=M["model"], processing_class=M["tok"], reward_funcs=[rew], train_dataset=ds,
                     args=args(GRPOConfig, num_generations=2, max_prompt_length=32, max_completion_length=int(os.environ.get('FDS_NEW', 24)), max_steps=2)); t = time.time(); S = []; tr.add_callback(type('CB', (__import__('transformers').TrainerCallback,), dict(on_step_begin=lambda s, *x, **k: S.append(-time.time()), on_step_end=lambda s, *x, **k: S.append(S.pop() + time.time())))()); tr.train()
    r = hist(tr); r["step_s"] = [round(x, 2) for x in S]; return r
def grpo_flag(f):
    def g():
        os.environ["UNSLOTH_DSV41_KV_CACHE"] = f; n = CACHE_STEPS[0]; r = grpo(); r["cache_steps"] = CACHE_STEPS[0] - n
        assert (r["cache_steps"] > 0) == (f == "1"), r; return r
    return g
def gen():
    FastLanguageModel.for_inference(M["model"]); t = M["tok"](["The capital of France is"], return_tensors="pt").to(M["model"].device)
    s = time.time(); o = M["model"].generate(**t, max_new_tokens=8, do_sample=False); FastLanguageModel.for_training(M["model"])
    return dict(text=M["tok"].decode(o[0]), s=round(time.time() - s, 1))
def save_lora():
    d = a.work + "/lora"; M["model"].save_pretrained(d); return {f: os.path.getsize(d + "/" + f) for f in os.listdir(d)}
def save_m(method):
    def f():
        d = a.work + "/" + method; M["model"].save_pretrained_merged(d, M["tok"], save_method=method)
        return {f: round(os.path.getsize(d + "/" + f) / 1e6) for f in sorted(os.listdir(d)) if f.endswith((".safetensors", ".json"))}
    return f
def ggufx():
    d = a.work + "/ggufx"; return str(M["model"].save_pretrained_gguf(d, M["tok"], quantization_method="q8_0"))[:500]
if cell("load", load) and cell("peft", peft):
    for d in a.do.split(","):
        cell(d, {"sft": lambda: sft(False), "packed": lambda: sft(True), "dpo": dpo, "grpo": grpo, "grpo_on": grpo_flag("1"), "grpo_off": grpo_flag("0"), "gen": gen, "lora": save_lora,
                 "m16": save_m("merged_16bit"), "mfp8": save_m("fp8"), "mnvfp4": save_m("nvfp4"), "gguf": ggufx}[d])
print("ENDCELL", flush=True)
