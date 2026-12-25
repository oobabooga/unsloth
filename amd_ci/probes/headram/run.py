import sys, os, json, time, torch, unsloth, traceback
from unsloth import FastLanguageModel, FastModel
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
where, api, out, d, TOK = sys.argv[1:6]; R = dict(where=where, api=api, core=unsloth.__file__, gpu=torch.cuda.get_device_name(0))
if not os.path.exists(d):
    torch.manual_seed(0); t = AutoTokenizer.from_pretrained(TOK)
    Qwen3ForCausalLM(Qwen3Config(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=64, vocab_size=512, tie_word_embeddings=False)).half().save_pretrained(d); t.save_pretrained(d)
A = {"fast": FastLanguageModel, "model": FastModel}[api]; bf = unsloth.is_bfloat16_supported()
def load():
    m, tok = A.from_pretrained(d, max_seq_length=128, load_in_4bit=False, device_map={"model": 0, "lm_head": "cpu"} if where == "ram" else {"": 0})
    R["head"] = [str(m.lm_head.weight.device), type(getattr(m.lm_head, "_hf_hook", None)).__name__]
    torch.manual_seed(3407); return A.get_peft_model(m, r=8, random_state=3407), tok
def cell(name, fn):
    torch.cuda.reset_peak_memory_stats()
    try: R[name] = dict(ok=True, out=fn())
    except Exception as e: R[name] = dict(ok=False, err=f"{type(e).__name__}: {str(e)[:200]}", at=[f"{x.filename.split('/')[-1]}:{x.lineno}" for x in traceback.extract_tb(e.__traceback__)[-4:]])
    R[name]["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3); print("CELL", where, api, name, json.dumps(R[name]), flush=True); json.dump(R, open(out, "w"))
from trl import GRPOTrainer, GRPOConfig, SFTTrainer, SFTConfig
from datasets import Dataset
a = dict(output_dir=d + "_o", max_steps=3, per_device_train_batch_size=2, report_to="none", logging_steps=1, save_strategy="no", bf16=bf, fp16=not bf, learning_rate=1e-3)
hist = lambda tr: [(h.get("loss"), h.get("grad_norm")) for h in tr.state.log_history if "grad_norm" in h]
def gen():
    m, tok = load(); A.for_inference(m); x = tok(["The sea is", "Two"], return_tensors="pt", padding=True).to("cuda")
    return [m.generate(**x, max_new_tokens=8, min_new_tokens=8, do_sample=False)[:, -8:].tolist(), m.generate(**tok("One", return_tensors="pt").to("cuda"), max_new_tokens=8, min_new_tokens=8, do_sample=False)[0, -8:].tolist()]
def sft():
    m, tok = load(); tr = SFTTrainer(model=m, processing_class=tok, train_dataset=Dataset.from_dict({"text": ["The sea is wide and the wind is cold today"] * 8}), args=SFTConfig(dataset_text_field="text", **a)); tr.train(); return hist(tr)
def grpo():
    m, tok = load(); tr = GRPOTrainer(model=m, processing_class=tok, reward_funcs=[lambda completions, **k: [float(i % 2) for i in range(len(completions))]], train_dataset=Dataset.from_dict({"prompt": ["Write a poem about the sea"] * 8}), args=GRPOConfig(num_generations=2, max_completion_length=16, **a)); tr.train(); return hist(tr)
def dpo():
    from trl import DPOTrainer, DPOConfig
    m, tok = load(); tr = DPOTrainer(model=m, processing_class=tok, train_dataset=Dataset.from_dict({"prompt": ["The sea is"] * 8, "chosen": [" wide and blue"] * 8, "rejected": [" a small car"] * 8}), args=DPOConfig(**a)); tr.train(); return hist(tr)
for n, f in (("generate", gen), ("sft", sft), ("grpo", grpo), ("dpo", dpo)): cell(n, f)
print("HEAD", where, api, R["head"], flush=True)
