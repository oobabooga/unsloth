#!/usr/bin/env python3
"""One arm: Qwen3-0.6B bf16 LoRA SFT for --steps steps on a fixed synthetic dataset, with torch.compile (Dynamo)
on or off as the parent set TORCHDYNAMO_DISABLE. Records losses, per-step seconds, Dynamo graph counts. Observes only."""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--steps", type = int, default = 40)
ap.add_argument("--fast-model", action = "store_true")
a = ap.parse_args()
res = {"stage": "start", "TORCHDYNAMO_DISABLE": os.environ.get("TORCHDYNAMO_DISABLE")}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f)


try:
    import unsloth
    import torch
    from unsloth import FastLanguageModel
    res.update(unsloth_file = unsloth.__file__, torch = torch.__version__, hip = torch.version.hip,
               device = torch.cuda.get_device_name(0), dynamo_disabled = bool(torch._dynamo.config.disable))
    try:
        import triton
        res["triton"] = getattr(triton, "__version__", "?")
    except Exception as e:
        res["triton"] = f"none: {e!r}"[:200]
    res["stage"] = "load"; save()
    t = time.time()
    FL = FastLanguageModel
    if a.fast_model:
        from unsloth import FastModel as FL
    model, tok = FL.from_pretrained(a.model, max_seq_length = 512, load_in_4bit = False, dtype = torch.bfloat16)
    if hasattr(tok, "tokenizer"):
        tok = tok.tokenizer
    model = FL.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth", random_state = 3407)
    res["load_s"] = round(time.time() - t, 1)
    from datasets import Dataset
    words = ("the quick brown fox jumps over the lazy dog while seven wizards quietly judge boxing matches "
             "under a pale moon and rivers carry stones toward distant valleys").split()
    texts = []
    for i in range(400):
        n = 120 + (i * 37) % 200
        texts.append(" ".join(words[(i * 7 + j * 3) % len(words)] for j in range(n)))
    ds = Dataset.from_dict({"text": texts})
    from trl import SFTTrainer, SFTConfig
    from transformers import TrainerCallback
    steps = []

    class CB(TrainerCallback):
        def on_step_begin(self, args, state, control, **k):
            torch.cuda.synchronize(); self.t = time.time()

        def on_step_end(self, args, state, control, **k):
            torch.cuda.synchronize(); steps.append(round(time.time() - self.t, 4))

    cfg = SFTConfig(dataset_text_field = "text", max_length = 512, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 1, max_steps = a.steps, learning_rate = 2e-4, logging_steps = 1,
                    optim = "adamw_torch", seed = 3407, output_dir = "outputs", report_to = "none",
                    lr_scheduler_type = "linear", warmup_steps = 2, bf16 = True, dataloader_num_workers = 0,
                    dataset_num_proc = 1)
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    res["stage"] = "train"; save()
    t = time.time()
    tr.train()
    res["train_s"] = round(time.time() - t, 1)
    res["losses"] = [h["loss"] for h in tr.state.log_history if "loss" in h]
    res["step_s"] = steps
    try:
        from torch._dynamo.utils import counters
        res["dynamo"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "graph_break", "frames", "inductor") and v}
        res["dynamo_disabled_end"] = bool(torch._dynamo.config.disable)
        res["compiled_cache_files"] = len([f for f in os.listdir(os.environ.get("UNSLOTH_COMPILE_LOCATION", "unsloth_compiled_cache")) if f.endswith(".py")]) if os.path.isdir(os.environ.get("UNSLOTH_COMPILE_LOCATION", "unsloth_compiled_cache")) else -1
        res["unique_graphs"] = counters["stats"].get("unique_graphs", 0)
        res["graph_breaks"] = sum(counters["graph_break"].values())
    except Exception as e:
        res["dynamo"] = repr(e)[:300]
    res["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    res["stage"] = "done"
except BaseException as e:
    res["error"] = repr(e)[:1500]
    res["traceback"] = traceback.format_exc()[-4000:]
save()
