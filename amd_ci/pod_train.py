import json, os, sys, time, torch
tag, steps, gc, length = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
from unsloth import FastLanguageModel
import unsloth
from trl import SFTTrainer, SFTConfig
from datasets import Dataset
from transformers import TrainerCallback
from unsloth.utils import attention_dispatch as ad
n = {"chunked": 0, "replayed": 0, "one_call": 0}
if hasattr(ad, "_rocm_chunked_math_sdpa"):
    f, r = ad._rocm_chunked_math_sdpa, ad._math_sdpa_rows
    def w(*a):
        o = f(*a); n["one_call" if o is None else "chunked"] += 1; return o
    def rr(*a):
        n["replayed"] += 1; return r(*a)
    ad._rocm_chunked_math_sdpa, ad._math_sdpa_rows = w, rr
model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-8B-bnb-4bit", max_seq_length=8192, load_in_4bit=True, dtype=torch.float16)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], use_gradient_checkpointing=(True if gc == "hf" else "unsloth"), random_state=3407)
g = torch.Generator().manual_seed(0)
rows = [{"input_ids": x, "labels": x, "attention_mask": [1] * length} for x in (torch.randint(1000, 90000, (length // 8,), generator=g).tolist() * 8 for _ in range(steps * 4))]
t = []
class C(TrainerCallback):
    def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.time()
    def on_step_end(self, *a, **k): torch.cuda.synchronize(); t.append(round(time.time() - self.t, 1)); print("STEP", tag, t[-1], n, flush=True)
res = {"tag": tag, "file": unsloth.__file__, "torch": torch.__version__, "arch": torch.cuda.get_device_properties(0).gcnArchName}
try:
    tr = SFTTrainer(model=model, processing_class=tok, train_dataset=Dataset.from_list(rows), callbacks=[C()], args=SFTConfig(max_length=8192, packing=False, per_device_train_batch_size=1, gradient_accumulation_steps=4, max_steps=steps, learning_rate=2e-4, fp16=True, bf16=False, optim="adamw_8bit", lr_scheduler_type="linear", report_to="none", output_dir="out_" + tag, logging_steps=1, dataset_kwargs={"skip_prepare_dataset": True}, save_strategy="no"))
    tr.train(); res["loss"] = [round(x["loss"], 4) for x in tr.state.log_history if "loss" in x]; res["ok"] = True
except torch.cuda.OutOfMemoryError as e: res["ok"] = False; res["error"] = "OOM " + str(e)[:200]
except Exception as e: res["ok"] = False; res["error"] = repr(e)[:300]
try:
    from unsloth.kernels.rocm_attention import ROCM_TILED_STATS; res["tiled"] = dict(ROCM_TILED_STATS)
except Exception as e: res["tiled"] = repr(e)
res.update(steps_s=t, counts=n, alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
print("RESULT", json.dumps(res), flush=True)
