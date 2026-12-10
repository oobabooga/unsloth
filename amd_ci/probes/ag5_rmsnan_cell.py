#!/usr/bin/env python3
"""One cell of the ag5 RMSNorm NaN probe (state's unsloth first on PYTHONPATH). JSON to --out.

stress: unsloth fast_rms_layernorm at head_dim 128 (the narrow-row kernel when selected) vs an fp32
        reference, many calls per shape; counts calls with non-finite output and mismatches.
sft:    packed (padding-free) LoRA SFT of Qwen3-0.6B, per-step loss / grad_norm / step times.
"""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required = True, choices = ["stress", "sft"])
ap.add_argument("--out", required = True)
ap.add_argument("--iters", type = int, default = 400)
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--pf", default = "auto")
a = ap.parse_args()
rec = {"mode": a.mode, "stage": "start"}


def dump():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(rec, f, indent = 1, default = str)


try:
    import unsloth
    import torch
    rec["unsloth_file"] = unsloth.__file__
    rec["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "unsloth": unsloth.__version__}
    rec["arch"] = torch.cuda.get_device_properties(0).gcnArchName if torch.version.hip else torch.cuda.get_device_name(0)
    from unsloth.kernels import rms_layernorm as rl
    rec["multirow_settings_128"] = rl._multirow_settings(128, torch.device("cuda:0"))
    if a.mode == "stress":
        class N(torch.nn.Module):
            def __init__(s, d):
                super().__init__()
                g = torch.Generator(device = "cuda").manual_seed(1)
                s.weight = torch.nn.Parameter((torch.randn(d, device = "cuda", generator = g) * 0.1 + 1).to(torch.bfloat16))
                s.variance_epsilon = 1e-6
        n = N(128)
        g = torch.Generator(device = "cuda").manual_seed(0)

        def ref(X):
            x = X.float()
            return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + 1e-6)).to(torch.bfloat16) * n.weight

        rec["shapes"] = {}
        for shape in [(1, 187, 16, 128), (1, 928, 8, 128), (1, 328, 16, 128), (2, 120, 16, 128), (1, 4000, 16, 128)]:
            nan_calls = mism = 0
            worst = 0.0
            t0 = time.time()
            for _ in range(a.iters):
                X = (torch.randn(shape, device = "cuda", generator = g) * 3).to(torch.bfloat16)
                Y = rl.fast_rms_layernorm(n, X, reuse_grad = True)
                if not bool(torch.isfinite(Y).all()):
                    nan_calls += 1
                d = (Y.float() - ref(X).float()).abs()
                d = torch.where(torch.isfinite(d), d, torch.zeros_like(d)).max().item()
                worst = max(worst, d)
                mism += d > 0.07
            torch.cuda.synchronize()
            rec["shapes"][str(shape)] = {"iters": a.iters, "nan_calls": nan_calls, "mismatch_calls": int(mism),
                                         "worst_abs": worst, "s": round(time.time() - t0, 2)}
            dump()
    else:
        from unsloth import FastLanguageModel
        from datasets import load_dataset
        from trl import SFTTrainer, SFTConfig
        from transformers import TrainerCallback
        model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 512,
                                                       dtype = torch.bfloat16, load_in_4bit = False)
        model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = "unsloth", random_state = 3407)
        ds = load_dataset("yahma/alpaca-cleaned", split = "train[:600]")
        eos = tok.eos_token
        ds = ds.map(lambda ex: {"text": [f"### Instruction:\n{i}\n### Input:\n{x}\n### Response:\n{o}{eos}"
                                         for i, x, o in zip(ex["instruction"], ex["input"], ex["output"])]},
                    batched = True, remove_columns = ds.column_names)

        class T(TrainerCallback):
            def __init__(s):
                s.t, s.last = [], None

            def on_step_begin(s, *x, **k):
                torch.cuda.synchronize(); s.last = time.time()

            def on_step_end(s, *x, **k):
                torch.cuda.synchronize(); s.t.append(time.time() - s.last)

        cb = T()
        cfg = SFTConfig(output_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ag5_sft"), per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4, max_steps = a.steps, learning_rate = 2e-4, lr_scheduler_type = "linear",
            warmup_steps = 2, logging_steps = 1, optim = "adamw_torch", bf16 = True, seed = 3407, data_seed = 3407,
            report_to = "none", save_strategy = "no", dataset_text_field = "text", max_length = 512, packing = False,
            dataset_num_proc = 1, **({} if a.pf == "auto" else {"padding_free": a.pf == "true"}))
        tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [cb])
        rec["padding_free"] = getattr(tr.args, "padding_free", None)
        tr.train()
        rec["losses"] = [h["loss"] for h in tr.state.log_history if "loss" in h]
        rec["grad_norms"] = [h.get("grad_norm") for h in tr.state.log_history if "loss" in h]
        rec["step_s"] = cb.t
    rec["stage"] = "done"
except Exception as e:
    rec["error"] = f"{type(e).__name__}: {e}"[:2000]
    rec["traceback"] = traceback.format_exc()[-4000:]
dump()
