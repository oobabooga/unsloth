#!/usr/bin/env python3
"""One training smoke cell (fresh process). Records losses, grad norms, step seconds, swap indices before and after
PEFT and at the end, peak memory, the unsloth / unsloth_zoo files imported. Observes only."""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--cell", required = True)
ap.add_argument("--steps", type = int, default = 8)
a = ap.parse_args()
res = {"stage": "start", "cell": a.cell}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f)


def swap_of(m):
    for obj in (m, getattr(m, "base_model", None), getattr(getattr(m, "base_model", None), "model", None)):
        sw = getattr(obj, "_unsloth_block_swap", None) if obj is not None else None
        if sw is not None:
            return [int(i) for i in (getattr(sw, "indices", []) or [])]
    return []


try:
    import unsloth
    import unsloth_zoo
    import torch
    from unsloth import FastLanguageModel
    res.update(unsloth_file = unsloth.__file__, unsloth_zoo_file = unsloth_zoo.__file__, torch = torch.__version__,
               hip = torch.version.hip, device = torch.cuda.get_device_name(0))
    res["stage"] = "load"; save()
    kw = dict(max_seq_length = 1024, dtype = torch.bfloat16)
    if a.cell.startswith("qlora"):
        kw.update(model_name = "unsloth/Qwen3.5-0.8B", load_in_4bit = True)
    elif a.cell.startswith("gguf"):
        kw.update(model_name = "unsloth/Qwen3.5-0.8B-GGUF", gguf_file = "Qwen3.5-0.8B-Q4_K_M.gguf", load_in_4bit = False)
    if a.cell.endswith("_int4"):
        kw["offload_layers"] = 4
    else:
        kw["offload_layers"] = "auto"
    if a.cell.endswith("_cap"):
        kw["max_memory"] = {0: "1GiB", "cpu": "64GiB"}
    res["kwargs"] = {k: str(v) for k, v in kw.items()}
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(**kw)
    res["load_s"] = round(time.time() - t, 1)
    if hasattr(tok, "tokenizer") and not hasattr(tok, "apply_chat_template"):
        tok = tok.tokenizer
    res["swap_load"] = swap_of(model)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                          "in_proj_qkv", "in_proj_z", "out_proj"],
        use_gradient_checkpointing = "unsloth", random_state = 3407)
    res["swap_peft"] = swap_of(model)
    from datasets import Dataset
    words = ("the quick brown fox jumps over the lazy dog while seven wizards quietly judge boxing matches "
             "under a pale moon and rivers carry stones toward distant valleys").split()
    texts = [" ".join(words[(i * 7 + j * 3) % len(words)] for j in range(120 + (i * 37) % 200)) for i in range(200)]
    ds = Dataset.from_dict({"text": texts})
    from trl import SFTTrainer, SFTConfig
    from transformers import TrainerCallback
    steps = []

    class CB(TrainerCallback):
        def on_step_begin(self, args, state, control, **k):
            torch.cuda.synchronize(); self.t = time.time()

        def on_step_end(self, args, state, control, **k):
            torch.cuda.synchronize(); steps.append(round(time.time() - self.t, 3))
            if len(steps) == 1:
                res["swap_after_step1"] = swap_of(model)

    optim = "paged_adamw_8bit" if a.cell.startswith("qlora") else "adamw_8bit"
    cfg = SFTConfig(dataset_text_field = "text", max_length = 512, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 1, max_steps = a.steps, learning_rate = 2e-4, logging_steps = 1,
                    optim = optim, seed = 3407, output_dir = "outputs", report_to = "none",
                    lr_scheduler_type = "linear", warmup_steps = 2, bf16 = True, dataloader_num_workers = 0,
                    dataset_num_proc = 1)
    res["optim"] = optim
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    torch.cuda.reset_peak_memory_stats()
    res["stage"] = "train"; save()
    t = time.time()
    tr.train()
    res["train_s"] = round(time.time() - t, 1)
    hist = [h for h in tr.state.log_history if "loss" in h]
    res["losses"] = [float(h["loss"]) for h in hist]
    res["grad_norms"] = [float(h.get("grad_norm") or 0.0) for h in hist]
    res["step_s"] = steps
    res["swap_end"] = swap_of(model)
    res["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    import math
    res["finite"] = bool(res["losses"]) and all(math.isfinite(x) for x in res["losses"])
    res["stage"] = "done"
except BaseException as e:
    res["error"] = repr(e)[:1500]
    res["traceback"] = traceback.format_exc()[-4000:]
save()
