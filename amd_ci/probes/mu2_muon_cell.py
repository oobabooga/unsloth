#!/usr/bin/env python3
"""One training cell: Qwen3-0.6B LoRA r16 (7 proj) SFT on 240 FineTome rows, optim via unsloth's build_training_args.
Writes JSON to --out. Observes only."""
import argparse, json, math, os, sys, time, traceback
p = argparse.ArgumentParser()
p.add_argument("--out", required = True); p.add_argument("--optim", required = True); p.add_argument("--lr", type = float, required = True)
p.add_argument("--lora16", action = "store_true"); p.add_argument("--model", default = "unsloth/Qwen3-0.6B")
p.add_argument("--steps", type = int, default = 30)
a = p.parse_args()
res = {"optim": a.optim, "lr": a.lr, "load_in_4bit": not a.lora16, "stage": "start"}
def dump():
    with open(a.out, "w", encoding = "utf-8") as f: json.dump(res, f, indent = 1, default = str)
try:
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    res.update(unsloth_file = unsloth.__file__, torch = torch.__version__, hip = torch.version.hip,
               device = torch.cuda.get_device_name(0), bf16 = torch.cuda.is_bf16_supported())
    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig
    import trl, transformers, peft
    res.update(trl = trl.__version__, transformers = transformers.__version__, peft = peft.__version__)
    import unsloth.optimizers.muon as M
    from unsloth.optimizers.muon import build_training_args
    res["stage"] = "load"; dump()
    torch.manual_seed(0)
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = 1024, load_in_4bit = not a.lora16)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth", random_state = 0)
    res["stage"] = "data"; dump()
    ds = load_dataset("mlabonne/FineTome-100k", split = "train[:2000]").shuffle(seed = 0).select(range(240))
    def render(batch):
        out = []
        for c in batch["conversations"]:
            msgs = [{"role": {"human": "user", "gpt": "assistant", "system": "system"}.get(m["from"], m["from"]), "content": m["value"]} for m in c]
            out.append(tok.apply_chat_template(msgs, tokenize = False))
        return {"text": out}
    ds = ds.map(render, batched = True, remove_columns = ds.column_names)
    bf16 = torch.cuda.is_bf16_supported()
    cfg = build_training_args(SFTConfig, output_dir = "out_" + a.optim, dataset_text_field = "text", max_length = 1024,
        packing = False, per_device_train_batch_size = 2, gradient_accumulation_steps = 4, max_steps = a.steps,
        warmup_steps = 5, learning_rate = a.lr, weight_decay = 0.001, lr_scheduler_type = "linear", optim = a.optim,
        seed = 0, data_seed = 0, logging_steps = 1, save_strategy = "no", report_to = "none", bf16 = bf16, fp16 = not bf16,
        dataset_num_proc = 1)
    res["cfg_optim"] = str(getattr(cfg, "optim", None))
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg)
    res["stage"] = "train"; dump()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    opt = trainer.optimizer
    inner = getattr(opt, "optimizer", opt)
    hist = trainer.state.log_history
    losses = [h["loss"] for h in hist if "loss" in h]
    gn = [h["grad_norm"] for h in hist if "grad_norm" in h]
    vals = losses + [g for g in gn if g is not None]
    res.update(stage = "done", opt_cls = type(inner).__name__, opt_wrapper = type(opt).__name__, losses = losses, grad_norms = gn,
               finite = bool(vals) and all(math.isfinite(float(v)) for v in vals), steps_logged = len(losses),
               peak_gb = torch.cuda.max_memory_allocated() / 1e9, sec_per_step = wall / a.steps, wall = wall,
               half_gram_triton_calls = dict(getattr(M, "_HALF_GRAM_CALLS", {})),
               ns_attrs = {k: str(getattr(inner, k, None)) for k in ("ns_dtype", "batched", "ns_steps", "distributed_ns")},
               param_groups = [{"n": len(g["params"]), **{k: (g[k] if not hasattr(g[k], "item") else float(g[k])) for k in g if k != "params" and isinstance(g[k], (int, float, str, bool))}} for g in inner.param_groups])
    try:
        dev = next(p for g in inner.param_groups for p in g["params"]).device
        res["ns_dtype_resolved"] = str(M._ns_dtype(dev, getattr(inner, "ns_dtype", "auto")))
    except Exception as e:
        res["ns_dtype_resolved"] = "err: " + repr(e)[:200]
except Exception as e:
    res["error"] = repr(e)[:2000]; res["traceback"] = traceback.format_exc()[-4000:]
dump()
