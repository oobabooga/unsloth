"""First vision SFT with an empty MIOpen user cache: seconds per step, then generate on new image sizes.
python sft.py LABEL STEPS [seed]     the tree on PYTHONPATH decides what runs"""
import json, os, sys, time
label, STEPS, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
import unsloth
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
import torch, transformers, trl, peft
from datasets import load_dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
from micro_count import kernels
torch.manual_seed(SEED)
model, tok = FastVisionModel.from_pretrained("unsloth/Qwen3-VL-2B-Instruct", load_in_4bit=True, dtype=torch.bfloat16, max_seq_length=2048, use_gradient_checkpointing="unsloth")
model = FastVisionModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=SEED)
FastVisionModel.for_training(model)
convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv3d)]
print("SETUP", json.dumps(dict(label=label, tree=os.path.dirname(unsloth.__file__), matmul=["_conv_forward" in m.__dict__ for m in convs], torch=torch.__version__, transformers=transformers.__version__, trl=trl.__version__, peft=peft.__version__, card=torch.cuda.get_device_name(0))), flush=True)
raw = load_dataset("unsloth/LaTeX_OCR", split="train[:%d]" % (STEPS * 2))
d = [{"messages": [{"role": "user", "content": [{"type": "text", "text": "Write the LaTeX representation for this image."}, {"type": "image", "image": r["image"]}]}, {"role": "assistant", "content": [{"type": "text", "text": r["text"]}]}]} for r in raw]
patches = []
for m in convs: m.register_forward_pre_hook(lambda m, a: patches.append(a[0].shape[0]))
class Clock(TrainerCallback):
    def on_step_begin(self, *a, **k):
        import faulthandler; faulthandler.cancel_dump_traceback_later(); os.environ.get("STACKS") and not hasattr(self, "k") and faulthandler.dump_traceback_later(8, repeat=True)
        torch.cuda.synchronize(); self.t = time.perf_counter(); self.k = kernels(); patches.clear()
    def on_step_end(self, args, state, control, **k):
        torch.cuda.synchronize(); print("STEP", json.dumps(dict(label=label, step=state.global_step, s=round(time.perf_counter() - self.t, 3), patches=list(patches), rows=kernels() - self.k)), flush=True)
cfg = SFTConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, warmup_steps=2, max_steps=STEPS, learning_rate=2e-4, logging_steps=1, optim="adamw_torch", lr_scheduler_type="linear", seed=SEED, data_seed=SEED, output_dir="run_" + label, report_to="none", save_strategy="no", remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, dataset_num_proc=1, max_length=2048, bf16=True, fp16=False)
tr = SFTTrainer(model=model, processing_class=tok, data_collator=UnslothVisionDataCollator(model, tok), train_dataset=d, args=cfg, callbacks=[Clock()])
torch.cuda.reset_peak_memory_stats(); t = time.time(); tr.train()
print("SFT", json.dumps(dict(label=label, steps=STEPS, seed=SEED, total_s=round(time.time() - t, 1), losses=[round(h["loss"], 4) for h in tr.state.log_history if "loss" in h], peak_mib=torch.cuda.max_memory_allocated() >> 20, cache_rows=kernels())), flush=True)
FastVisionModel.for_inference(model); from PIL import Image
for size in ((640, 352), (416, 544), (640, 352)):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Write the LaTeX representation for this image."}]}]
    b = tok(raw[0]["image"].convert("RGB").resize(size, Image.BICUBIC), tok.apply_chat_template(msg, add_generation_prompt=True), add_special_tokens=False, return_tensors="pt").to("cuda")
    torch.cuda.synchronize(); t = time.perf_counter(); o = model.generate(**b, max_new_tokens=24, do_sample=False); torch.cuda.synchronize()
    print("GEN", json.dumps(dict(label=label, size=size, s=round(time.perf_counter() - t, 3), text=tok.batch_decode(o[:, b["input_ids"].shape[1]:], skip_special_tokens=True)[0][:80])), flush=True)
