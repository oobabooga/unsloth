"""Vision SFT with one image size, held-out loss of the trained adapter.
python sft_seed.py LABEL STEPS SEED"""
import json, os, sys, time
label, STEPS, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0
import unsloth
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
import torch, transformers, trl, peft
if "imm" in label: torch.backends.miopen.immediate = True
from PIL import Image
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
def rows(split): return [{"messages": [{"role": "user", "content": [{"type": "text", "text": "Write the LaTeX representation for this image."}, {"type": "image", "image": r["image"].convert("RGB").resize((448, 160), Image.BICUBIC)}]}, {"role": "assistant", "content": [{"type": "text", "text": r["text"]}]}]} for r in load_dataset("unsloth/LaTeX_OCR", split=split)]
d, held = rows("train[:%d]" % (STEPS * 2)), rows("test[:160]")
patches = []
for m in convs: m.register_forward_pre_hook(lambda m, a: patches.append(a[0].shape[0]))
class Clock(TrainerCallback):
    def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.perf_counter(); self.k = kernels(); patches.clear()
    def on_step_end(self, args, state, control, **k):
        torch.cuda.synchronize(); print("STEP", json.dumps(dict(label=label, step=state.global_step, s=round(time.perf_counter() - self.t, 3), patches=list(patches), rows=kernels() - self.k)), flush=True)
cfg = SFTConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, warmup_steps=2, max_steps=STEPS, learning_rate=2e-4, logging_steps=1, optim="adamw_torch", lr_scheduler_type="linear", seed=SEED, data_seed=SEED, output_dir="run_" + label, report_to="none", save_strategy="no", remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, dataset_num_proc=1, max_length=2048, bf16=True, fp16=False)
coll = UnslothVisionDataCollator(model, tok); os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
def heldout():
    model.eval(); tot = cnt = 0.0
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(held), 2):
            b = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in coll(held[i:i + 2]).items()}; b.pop("num_items_in_batch", None); y = b.pop("labels")[:, 1:]; lg = model(**b).logits[:, :-1].float()
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="sum").item(); cnt += (y != -100).sum().item()
    model.train(); return tot / cnt
before = heldout(); FastVisionModel.for_training(model)
tr = SFTTrainer(model=model, processing_class=tok, data_collator=UnslothVisionDataCollator(model, tok), train_dataset=d, args=cfg, callbacks=[Clock()])
torch.cuda.reset_peak_memory_stats(); t = time.time(); tr.train()
print("SFT", json.dumps(dict(label=label, steps=STEPS, seed=SEED, total_s=round(time.time() - t, 1), losses=[round(h["loss"], 4) for h in tr.state.log_history if "loss" in h], peak_mib=torch.cuda.max_memory_allocated() >> 20, cache_rows=kernels())), flush=True)
FastVisionModel.for_training(model); print("SEED", json.dumps(dict(label=label, seed=SEED, before=before, heldout=heldout(), matmul=["_conv_forward" in m.__dict__ for m in convs])), flush=True)
