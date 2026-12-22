# One finetune in one process; prints nothing useful, writes one JSON.
import time; T0 = time.perf_counter()
import argparse, json, os, sys, threading
p = argparse.ArgumentParser()
p.add_argument("--lib", default="unsloth"); p.add_argument("--model", default="unsloth/Qwen3-0.6B")
p.add_argument("--bits", type=int, default=16); p.add_argument("--dtype", default="auto")
p.add_argument("--task", default="sft"); p.add_argument("--steps", type=int, default=8)
p.add_argument("--ga", type=int, default=2); p.add_argument("--bs", type=int, default=2)
p.add_argument("--seq", type=int, default=512); p.add_argument("--optim", default="adamw_8bit")
p.add_argument("--gc", default="default"); p.add_argument("--full", action="store_true")
p.add_argument("--profile", action="store_true"); p.add_argument("--out", required=True)
a = p.parse_args()
R = {"args": vars(a)}
def rss():
    if sys.platform == "win32":
        import psutil; return psutil.Process().memory_info().peak_wset / 1e9
    import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform != "darwin" else 1e9)
CUR = [0.0]
def watch():
    try: import psutil
    except ImportError: return
    pr = psutil.Process()
    while True:
        m = pr.memory_info(); CUR[0] = max(CUR[0], (m.rss - getattr(m, "shared", 0)) / 1e9); time.sleep(0.1)
threading.Thread(target=watch, daemon=True).start()
if a.lib == "unsloth":
    import unsloth
    from unsloth import FastLanguageModel
import torch
from datasets import Dataset, load_dataset
from trl import SFTConfig, SFTTrainer
if a.task == "dpo": from trl import DPOConfig, DPOTrainer
from transformers import TrainerCallback
R["import_s"] = time.perf_counter() - T0
T = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
if a.lib == "unsloth":
    kw = {} if a.dtype == "auto" else {"dtype": getattr(torch, a.dtype)}
    for q in os.environ.get("CPUP_PATCH", "").split("+"):
        if q == "head":
            from unsloth_zoo.cpu import ops; ops._native_bf16_gemm = lambda: True
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=a.seq, load_in_4bit=a.bits == 4,
        load_in_8bit=a.bits == 8, full_finetuning=a.full, **kw)
    if not a.full:
        model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, target_modules=T, random_state=3407,
                                                 use_gradient_checkpointing={"0": False, "1": True}.get(a.gc, "unsloth"))
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = {}
    if a.bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=getattr(torch, a.dtype))
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), **kw)
    if not a.full:
        torch.manual_seed(3407)
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, target_modules=T, task_type="CAUSAL_LM"))
R["load_s"] = time.perf_counter() - T0
rows = load_dataset("yahma/alpaca-cleaned", split="train[:4000]")
text = [f"### Instruction:\n{r['instruction']}\n{r['input']}\n### Response:\n{r['output']}" for r in rows]
if a.task == "sft":      # every row at least seq tokens: full 2 x 512 batches
    joined, cur = [], ""
    for t in text:
        cur += t + "\n\n"
        if len(cur) > a.seq * 7: joined.append(cur); cur = ""
        if len(joined) >= 256: break
    ds = Dataset.from_dict({"text": joined})
elif a.task in ("packed", "short"):
    ds = Dataset.from_dict({"text": text[:2000]})
elif a.task == "grpo":
    ds = Dataset.from_dict({"prompt": [f"### Instruction:\n{r['instruction']}\n{r['input']}\n### Response:\n" for r in rows][:400]})
else:
    ds = Dataset.from_dict({"prompt": [f"### Instruction:\n{r['instruction']}\n{r['input']}\n### Response:\n" for r in rows][:400],
        "chosen": [r["output"] for r in rows][:400], "rejected": [rows[i + 1]["output"] for i in range(400)]})
common = dict(output_dir=os.path.join(os.path.dirname(os.path.abspath(a.out)), "ck"), per_device_train_batch_size=a.bs,
    gradient_accumulation_steps=a.ga, max_steps=a.steps, learning_rate=2e-4, logging_steps=1, optim=a.optim, seed=3407,
    report_to="none", save_strategy="no", warmup_steps=2, weight_decay=0.01)
import inspect
if a.gc != "default" and a.lib == "stock": common["gradient_checkpointing"] = a.gc == "1"
if a.lib == "stock":
    common["use_cpu"] = True
    common["bf16"] = a.dtype == "bfloat16"; common["fp16"] = False
if a.task == "grpo": from trl import GRPOConfig, GRPOTrainer
C = DPOConfig if a.task == "dpo" else GRPOConfig if a.task == "grpo" else SFTConfig
names = inspect.signature(C.__init__).parameters
if a.task == "grpo": common.update(num_generations=4, max_completion_length=64, per_device_train_batch_size=4, gradient_accumulation_steps=1)
else: common["max_length" if "max_length" in names or a.lib == "stock" else "max_seq_length"] = a.seq
if a.task == "packed": common["packing"] = True
if a.task in ("sft", "packed", "short"): common["dataset_text_field"] = "text"
prof = None
class CB(TrainerCallback):
    def __init__(s): s.t = []; s.b = None
    def on_step_begin(s, args, state, control, **k):
        global prof
        s.b = time.perf_counter()
        if state.global_step == 0: R["train_start_s"] = s.b - T0
        if a.profile and state.global_step == 3:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True); prof.__enter__()
    def on_step_end(s, args, state, control, **k):
        s.t.append(time.perf_counter() - s.b)
        if len(s.t) == 1: R["first_step_done_s"] = time.perf_counter() - T0
        if a.profile and state.global_step == 5: prof.__exit__(None, None, None)
cb = CB()
Tr = DPOTrainer if a.task == "dpo" else GRPOTrainer if a.task == "grpo" else SFTTrainer
if a.task == "grpo": tr = Tr(model=model, args=C(**common), train_dataset=ds, processing_class=tok, callbacks=[cb], reward_funcs=[lambda completions, **k: [float(len(set(c)) % 7) for c in completions]])
else: tr = Tr(model=model, args=C(**common), train_dataset=ds, processing_class=tok, callbacks=[cb])
R["trainer_s"] = time.perf_counter() - T0
R["rss_before_train"] = rss()
try:
    import faulthandler; faulthandler.enable()
except Exception: pass
f0 = None
if sys.platform != "win32":
    import resource; f0 = resource.getrusage(resource.RUSAGE_SELF)
tr.train()
if f0:
    f1 = resource.getrusage(resource.RUSAGE_SELF)
    R["minflt_per_step"] = (f1.ru_minflt - f0.ru_minflt) // a.steps; R["sys_s"] = f1.ru_stime - f0.ru_stime; R["user_s"] = f1.ru_utime - f0.ru_utime
R["wall_s"] = time.perf_counter() - T0
R["steps"] = cb.t
s = sorted(cb.t[2:]); R["step_med"] = s[len(s) // 2]
if not a.profile and a.lib == "unsloth":
    import hashlib
    R["adapter_sha"] = hashlib.sha256(b"".join(q.detach().float().numpy().tobytes() for n, q in sorted(model.named_parameters()) if q.requires_grad)).hexdigest()[:16] if not a.full else None
R["losses"] = [h["loss"] for h in tr.state.log_history if "loss" in h]
R["grad_norms"] = [h.get("grad_norm") for h in tr.state.log_history if "loss" in h]
R["num_tokens"] = [h.get("num_tokens") for h in tr.state.log_history if "loss" in h][-1:]
R["peak_rss_gb"] = rss(); R["peak_private_gb"] = CUR[0]
R["threads"] = torch.get_num_threads(); R["optimizer"] = type(getattr(tr.optimizer, "optimizer", tr.optimizer)).__name__
R["autocast"] = [bool(tr.args.bf16), bool(tr.args.fp16), bool(tr.args.gradient_checkpointing)]
R["param_dtypes"] = sorted({f"{n.split('.')[-3]}:{q.dtype}" for n, q in list(model.named_parameters())[:60]})[:12]
import transformers, trl, peft
if a.lib == "unsloth": import unsloth_zoo; R["zoo_file"] = unsloth_zoo.__file__
R["versions"] = dict(torch=torch.__version__, transformers=transformers.__version__, trl=trl.__version__, peft=peft.__version__)
if prof is not None:
    R["profile"] = [(e.key, str(e.input_shapes)[:160], e.self_cpu_time_total / 1e6, e.count)
        for e in sorted(prof.key_averages(group_by_input_shape=True), key=lambda e: -e.self_cpu_time_total)[:150]]
    R["profile_total"] = sum(e.self_cpu_time_total for e in prof.key_averages()) / 1e6
    R["profile_steps_s"] = cb.t[3:5]
json.dump(R, open(a.out, "w"), default=str)
sys.stdout.flush(); sys.stderr.flush(); os._exit(0) if sys.platform == "win32" else None
