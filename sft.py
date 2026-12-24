"""First vision SFT with an empty MIOpen user cache: seconds per step, and how much of it is patch_embed.proj.
python sft.py conv|matmul|unsloth STEPS     unsloth = whatever the installed tree does"""
import json, os, sys, time
arm, STEPS = sys.argv[1], int(sys.argv[2])
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
import torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
from micro_count import kernels
torch.manual_seed(0)
model, tok = FastVisionModel.from_pretrained("unsloth/Qwen3-VL-2B-Instruct", load_in_4bit=True, dtype=torch.bfloat16, max_seq_length=2048, use_gradient_checkpointing="unsloth")
model = FastVisionModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=0)
FastVisionModel.for_training(model)
projs = [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv3d)]; print("CONVS", [(n, type(m).__name__, tuple(m.weight.shape), str(m.weight.dtype)) for n, m in projs], flush=True)
calls = []
for _, m in projs:
    stock = m.forward
    def fwd(x, m=m, stock=stock):
        torch.cuda.synchronize(); t = time.perf_counter()
        y = F.linear(x.flatten(1), m.weight.flatten(1), m.bias).view(x.shape[0], -1, 1, 1, 1) if arm == "matmul" else stock(x)
        torch.cuda.synchronize(); calls.append((x.shape[0], round(time.perf_counter() - t, 3))); return y
    m.forward = fwd
d = load_dataset("unsloth/LaTeX_OCR", split="train[:%d]" % (STEPS * 2))
d = [{"messages": [{"role": "user", "content": [{"type": "text", "text": "Write the LaTeX representation for this image."}, {"type": "image", "image": r["image"]}]}, {"role": "assistant", "content": [{"type": "text", "text": r["text"]}]}]} for r in d]
class Clock(TrainerCallback):
    def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.perf_counter(); self.k = kernels(); calls.clear()
    def on_step_end(self, args, state, control, **k):
        torch.cuda.synchronize(); print("STEP", json.dumps(dict(arm=arm, step=state.global_step, s=round(time.perf_counter() - self.t, 3), proj=list(calls), rows=kernels() - self.k)), flush=True)
cfg = SFTConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, warmup_steps=2, max_steps=STEPS, learning_rate=2e-4, logging_steps=1, optim="adamw_torch", lr_scheduler_type="linear", seed=0, data_seed=0, output_dir="run_" + arm, report_to="none", save_strategy="no", remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, max_length=2048, bf16=True, fp16=False)
tr = SFTTrainer(model=model, processing_class=tok, data_collator=UnslothVisionDataCollator(model, tok), train_dataset=d, args=cfg, callbacks=[Clock()])
torch.cuda.reset_peak_memory_stats(); t = time.time(); tr.train()
print("SFT", json.dumps(dict(arm=arm, steps=STEPS, total_s=round(time.time() - t, 1), losses=[round(h["loss"], 4) for h in tr.state.log_history if "loss" in h], peak_mib=torch.cuda.max_memory_allocated() >> 20, cache_rows=kernels())), flush=True)
