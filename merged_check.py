# SPDX-License-Identifier: AGPL-3.0-only
"""extra944.py : in the installed Studio's Python on a card: 8 steps of DPO with a max_seq_length that is no multiple of 128, then the merged 16-bit save, loaded again and asked. Last line EXTRA DONE rc N"""
import unsloth  # noqa: F401  (first)
import json, sys, tempfile, torch
from unsloth import FastLanguageModel, PatchDPOTrainer
PatchDPOTrainer(); from datasets import Dataset; from trl import DPOConfig, DPOTrainer
M = "unsloth/gemma-3-270m-it"; bad = []; T = tempfile.mkdtemp(prefix="extra_")
def step(n, ok, **k): ok or bad.append(n); print("EXTRA", "PASS" if ok else "FAIL", n, json.dumps(k, default=str)[:700], flush=True)
def ask(m, t):
    FastLanguageModel.for_inference(m); i = t.apply_chat_template([{"role": "user", "content": "What is the capital of France? One word."}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda"); return t.decode(m.generate(**i, max_new_tokens=12, do_sample=False)[0][i["input_ids"].shape[1]:], skip_special_tokens=True)
try:
    m, t = FastLanguageModel.from_pretrained(M, max_seq_length=1000, load_in_4bit=False); m = FastLanguageModel.get_peft_model(m, r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"], random_state=3407)
    C = [("France", "Paris"), ("Italy", "Rome"), ("Japan", "Tokyo"), ("Spain", "Madrid"), ("Egypt", "Cairo"), ("Peru", "Lima"), ("Norway", "Oslo"), ("Kenya", "Nairobi")]; f = lambda c: t.apply_chat_template([{"role": "user", "content": "What is the capital of %s? One word." % c}], tokenize=False, add_generation_prompt=True).removeprefix(t.bos_token or "")
    d = Dataset.from_list([{"prompt": f(c), "chosen": a + "<end_of_turn>", "rejected": ("I do not know. " * 260 if i == 0 else "Berlin") + "<end_of_turn>"} for i, (c, a) in enumerate(C)])
    r = DPOTrainer(model=m, ref_model=None, args=DPOConfig(per_device_train_batch_size=2, max_steps=8, learning_rate=2e-4, logging_steps=1, max_length=1000, max_prompt_length=500, output_dir=T, report_to="none", seed=3407), train_dataset=d, processing_class=t); r.train(); L = [h["loss"] for h in r.state.log_history if "loss" in h]
    step("DPO, 8 steps, length 1000", len(L) == 8 and all(x == x and x < 50 for x in L) and sum(L[-3:]) < sum(L[:3]), losses=[round(x, 4) for x in L])
except Exception as e: step("DPO, 8 steps, length 1000", False, error=repr(e)[:600])
try:
    a = ask(m, t); m.save_pretrained_merged(T + "/merged", t, save_method="merged_16bit"); del m; torch.cuda.empty_cache(); m2, t2 = FastLanguageModel.from_pretrained(T + "/merged", max_seq_length=1000, load_in_4bit=False); b = ask(m2, t2); step("merged 16-bit save, loaded again", "Paris" in b, before=a, after=b)
except Exception as e: step("merged 16-bit save, loaded again", False, error=repr(e)[:600])
print("EXTRA DONE rc", len(bad), flush=True); sys.exit(bool(bad))
