"""One training process on the 2-layer full-width Qwen3-30B-A3B copy: first-step time split into MoE autotune /
Triton bench / JIT, steady step time, losses. Prints one 'G753RES {json}' line."""
import json
import os
import statistics
import sys
import time

T0 = time.time()
os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
MODEL, SEQ, STEPS, WORK = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
import torch  # noqa: E402

torch.set_num_threads(8)
import unsloth  # noqa: E402,F401
from unsloth import FastModel  # noqa: E402

t_import = time.time() - T0
import g753_bench_hook as hook  # noqa: E402

hook.install()
import unsloth.kernels.moe.autotune_cache as ac  # noqa: E402

AT = {"n": 0, "s": 0.0, "calls": []}
_orig_run = ac._run_moe_autotuning


def _run(*a, **k):
    t = time.perf_counter()
    try:
        return _orig_run(*a, **k)
    finally:
        dt = time.perf_counter() - t
        AT["n"] += 1
        AT["s"] += dt
        AT["calls"].append({"args": [str(x) for x in a[:5]], "s": round(dt, 2)})


ac._run_moe_autotuning = _run
from transformers import TrainerCallback  # noqa: E402


class CB(TrainerCallback):
    def __init__(self):
        self.steps, self.t, self.tb = [], None, None

    def on_train_begin(self, *a, **k):
        torch.cuda.synchronize()
        self.tb = time.time()

    def on_step_begin(self, *a, **k):
        torch.cuda.synchronize()
        self.t = time.time()
        if not self.steps:
            self.pre_first = self.t - self.tb
        if len(self.steps) == 1:
            self.snap1 = (AT["s"], AT["n"], dict(hook.ST), dict(hook.CN))

    def on_step_end(self, *a, **k):
        torch.cuda.synchronize()
        self.steps.append(time.time() - self.t)


t = time.time()
model, tok = FastModel.from_pretrained(MODEL, max_seq_length=SEQ, load_in_4bit=False, load_in_16bit=True)
load_s = time.time() - t
t = time.time()
model = FastModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407,
                                 use_gradient_checkpointing="unsloth", finetune_vision_layers=False,
                                 finetune_language_layers=True, finetune_attention_modules=True,
                                 finetune_mlp_modules=True)
peft_s = time.time() - t
at_pre = (AT["s"], AT["n"])
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

g = torch.Generator().manual_seed(0)
rows = torch.randint(100, 150000, (128, SEQ), generator=g).tolist()
ds = Dataset.from_dict({"input_ids": rows, "attention_mask": [[1] * SEQ for _ in rows]})
bf16 = torch.cuda.is_bf16_supported()
cfg = SFTConfig(output_dir=os.path.join(WORK, "trainer"), per_device_train_batch_size=2,
                gradient_accumulation_steps=1, max_steps=STEPS, learning_rate=2e-4, warmup_steps=1,
                logging_steps=1, optim="adamw_torch", report_to="none", save_strategy="no", bf16=bf16,
                fp16=not bf16, max_length=SEQ, packing=False, dataset_kwargs={"skip_prepare_dataset": True},
                dataloader_num_workers=0, seed=3407)
cb = CB()
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg, callbacks=[cb])
trainer.train()
snap = getattr(cb, "snap1", (AT["s"], AT["n"], dict(hook.ST), dict(hook.CN)))
steady = cb.steps[2:]
p = torch.cuda.get_device_properties(0)
res = {"import_s": round(t_import, 1), "load_s": round(load_s, 1), "peft_s": round(peft_s, 1),
       "pre_first_step_s": round(getattr(cb, "pre_first", -1), 2), "first_step_s": round(cb.steps[0], 2),
       "steps": [round(x, 4) for x in cb.steps],
       "steady_median_s": round(statistics.median(steady), 4) if steady else None,
       "moe_autotune_first_step_s": round(snap[0] - at_pre[0], 2), "moe_autotune_calls_first_step": snap[1] - at_pre[1],
       "moe_autotune_total_s": round(AT["s"], 2), "moe_autotune_calls": AT["calls"],
       "bench_first_step_s": round(snap[2].get("bench", 0.0), 2), "benches_first_step": snap[3].get("bench", 0),
       "jit_first_step_s": round(snap[2].get("jit", 0.0), 2), "jit_first_step_n": snap[3].get("jit", 0),
       "bench_records": hook.RECORDS,
       "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h],
       "gpu": torch.cuda.get_device_name(), "arch": getattr(p, "gcnArchName", None), "hip": torch.version.hip,
       "torch": torch.__version__, "triton": __import__("triton").__version__,
       "autotuning_file": __import__("unsloth.kernels.moe.grouped_gemm.kernels.autotuning", fromlist=["x"]).__file__,
       "unsloth_file": unsloth.__file__, "wall_s": round(time.time() - T0, 1)}
try:
    from unsloth_zoo.temporary_patches import moe_utils as mu
    res["moe_backend"] = mu.select_moe_backend()
    import unsloth_zoo
    res["zoo"] = unsloth_zoo.__version__
except Exception as e:  # noqa: BLE001
    res["moe_backend"] = f"err {e}"
print("G753RES " + json.dumps(res), flush=True)
