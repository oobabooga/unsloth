#!/usr/bin/env python3
"""One AM27 training cell (observes only, JSON to --out).

Items (Qwen3 --model, LoRA r16 all linears unless noted, SFTTrainer, bs 2 x ga 2, len 512):
  fp8     qat_scheme fp8-fp8 (#23197)
  int4    qat_scheme int4 with UNSLOTH_QAT_WEIGHT_MEMO=0 set by the driver (#23207: every step a memo miss)
  actq    qat_scheme int8-int4 (#23217: activation quantized merged QAT-LoRA adapter shortcut)
  vocabft full_finetuning + qat_scheme int4 (#23232: trainable vocab row block recompute)
  gguf    gguf_packed Q4_K_M loaded twice, LoRA on the second load (#23209)
  lora    plain bf16 LoRA (#23223: int8 auto decision must stay off on ROCm)
"""
from __future__ import annotations

import argparse, contextlib, io, json, math, os, random, statistics, sys, time, traceback
from pathlib import Path

WORDS = ("the of and to in is was for on as with by he at from his an were are which this be or has had not but "
         "first one their its new after who they have two also been other more all she time year can city state "
         "river music school family war world house water light number system people group under began").split()

ap = argparse.ArgumentParser()
ap.add_argument("--item", required = True)
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--steps", type = int, default = 12)
ap.add_argument("--work", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"stage": "start", "item": a.item, "model": a.model,
             "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


log = io.StringIO()
try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch, transformers, trl, peft, unsloth_zoo
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    res["unsloth_file"] = unsloth.__file__
    res["zoo_file"] = unsloth_zoo.__file__
    v = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
         "trl": trl.__version__, "peft": peft.__version__, "unsloth_zoo": unsloth_zoo.__version__}
    try:
        import torchao
        v["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        v["torchao"] = f"ERR {e}"[:100]
    v["device"] = torch.cuda.get_device_name(0)
    v["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    v["capability"] = list(torch.cuda.get_device_capability(0))
    res["versions"] = v
    res["stage"] = "imported"
    dump()
    dev = torch.device("cuda")

    counters = {"exact_lora_forward": 0, "merged_adapter_grad": 0, "fp8_fast_checks": None, "fp8_fast_taken": 0,
                "recompute_checkpoint_calls": 0}
    if a.item == "actq":
        import unsloth.models._qat_lora_merged as qlm
        real_exact = qlm._exact_lora_forward

        def exact(self, x, *args, **kwargs):
            counters["exact_lora_forward"] += 1
            return real_exact(self, x, *args, **kwargs)

        qlm._exact_lora_forward = exact
        if hasattr(qlm, "_MergedAdapterGrad"):
            real_cls = qlm._MergedAdapterGrad

            class Counting(real_cls):
                @staticmethod
                def forward(ctx, *args):
                    counters["merged_adapter_grad"] += 1
                    return real_cls.forward(ctx, *args)

            qlm._MergedAdapterGrad = Counting
    if a.item == "fp8":
        import unsloth.models._qat_fp8_ste as f8
        if hasattr(f8, "_selective_checkpoint_active"):
            real_sac = f8._selective_checkpoint_active
            counters["fp8_fast_checks"] = 0

            def sac():
                counters["fp8_fast_checks"] += 1
                r = real_sac()
                if not r:
                    counters["fp8_fast_taken"] += 1
                return r

            f8._selective_checkpoint_active = sac
    if a.item == "vocabft":
        import unsloth.models._qat_weight_memo as qwm
        if hasattr(qwm, "_recompute_trainable"):
            real_rt = qwm._recompute_trainable
            counters["recompute_decisions"] = []

            def rt(q, w):
                r = real_rt(q, w)
                counters["recompute_decisions"].append(bool(r))
                return r

            qwm._recompute_trainable = rt

    t0 = time.perf_counter()
    if a.item == "gguf":
        repo = a.model.replace("unsloth/", "unsloth/") + "-GGUF"
        fname = a.model.split("/")[-1] + "-Q4_K_M.gguf"
        loads = []
        for i in range(2):
            model, tok = FastLanguageModel.from_pretrained(repo, gguf_file = fname, gguf_packed = True,
                                                           max_seq_length = 512, dtype = torch.bfloat16)
            rec = {"load": i, "attn": getattr(model.config, "_attn_implementation", None),
                   "packed_linears": sum(1 for m in model.modules() if type(m).__name__ == "UnslothGGUFLinear")}
            try:
                with torch.no_grad():
                    lg = model(**tok(["the city was first"], return_tensors = "pt").to(dev)).logits
                rec["forward_finite"] = bool(torch.isfinite(lg).all())
            except Exception as e:  # noqa: BLE001
                rec["forward_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            loads.append(rec)
            res["loads"] = loads
            dump()
            if i == 0:
                del model
                torch.cuda.empty_cache()
    elif a.item == "vocabft":
        model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = 512, load_in_4bit = False,
                                                       dtype = torch.bfloat16, full_finetuning = True,
                                                       qat_scheme = "int4")
    else:
        model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = 512, load_in_4bit = False,
                                                       dtype = torch.bfloat16)
    res["load_s"] = time.perf_counter() - t0
    if a.item != "vocabft":
        pk = dict(r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
                  target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                  use_gradient_checkpointing = "unsloth")
        if a.item == "fp8":
            pk.update(qat_scheme = "fp8-fp8")
        elif a.item == "int4":
            pk.update(qat_scheme = "int4")
        elif a.item == "actq":
            pk.update(qat_scheme = "int8-int4")
        model = FastLanguageModel.get_peft_model(model, **pk)
    fq = [n for n, m in model.named_modules() if getattr(m, "weight_fake_quantizer", None) is not None]
    res["fake_quantized_linears"] = len(fq)
    res["lm_head_fake_quantized"] = any(n.endswith("lm_head") for n in fq)
    if a.item == "lora":
        try:
            from unsloth.models.float8_training import int8_lora_auto_reason
            res["int8_auto_reason"] = int8_lora_auto_reason(model)
        except Exception as e:  # noqa: BLE001
            res["int8_auto_reason"] = f"ERR {type(e).__name__}: {str(e)[:300]}"
        res["int8_modules"] = sum(1 for m in model.modules() if "int8" in type(m).__name__.lower())
    res["stage"] = "loaded"
    dump()

    rng = random.Random(0)
    texts = [" ".join(rng.choice(WORDS) for _ in range(rng.choice([300, 340, 380]))) + "." for _ in range(64)]
    ds = Dataset.from_dict({"text": texts})
    times, marks = {}, {}

    class CB(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            marks["t"] = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            times[int(state.global_step)] = time.perf_counter() - marks["t"]

    cfg = SFTConfig(output_dir = str(a.work / "out"), max_steps = a.steps, per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 2, learning_rate = 2e-5 if a.item == "vocabft" else 2e-4,
                    logging_steps = 1, seed = 3407, report_to = "none", max_length = 512, dataset_text_field = "text",
                    optim = "adamw_torch", lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True,
                    save_strategy = "no", dataloader_num_workers = 0, packing = False)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    res["stage"] = "training"
    dump()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free0, total0 = torch.cuda.mem_get_info()
    res["free_mib_before_train"] = free0 / 2**20
    with contextlib.redirect_stdout(log):
        trainer.train()
    torch.cuda.synchronize()
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    res["losses"] = {int(h["step"]): float(h["loss"]) for h in trainer.state.log_history if "loss" in h}
    res["finite_losses"] = bool(res["losses"]) and all(math.isfinite(x) for x in res["losses"].values())
    res["step_s"] = times
    timed = [times[s] for s in sorted(times) if s > 2]
    res["step_s_med"] = statistics.median(timed) if timed else None
    if a.item in ("int4", "vocabft"):
        try:
            from unsloth.models._qat_weight_memo import qat_weight_memo_stats
            res["memo_stats"] = qat_weight_memo_stats()
        except Exception as e:  # noqa: BLE001
            res["memo_stats"] = {"error": repr(e)[:200]}
    if a.item == "actq":
        try:
            from unsloth.models._qat_lora_merged import qat_lora_merged_stats
            res["merged_stats"] = qat_lora_merged_stats()
        except Exception as e:  # noqa: BLE001
            res["merged_stats"] = {"error": repr(e)[:200]}
    if a.item == "vocabft":
        d = counters.get("recompute_decisions")
        counters["recompute_decisions"] = None if d is None else {"n": len(d), "true": sum(d)}
    res["engage"] = counters
    res["stage"] = "done"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
res["log_tail"] = log.getvalue()[-1500:]
dump()
