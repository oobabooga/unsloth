#!/usr/bin/env python3
"""One AM26 training cell: Qwen3-0.6B LoRA through SFTTrainer for one item. Observes only; JSON to --out.

Items:
  distill  qat_scheme int4 + qat_distill=True (#23191): fused CE called without grad for pure KD
  fp8      qat_scheme fp8-fp8 (#23197): rowwise fp8 fake quant in one FP32 scratch
  int4     qat_scheme int4 (#23207): vocab sized frozen int4 weight (tied lm_head) in row blocks on a memo miss
  muon     optim muon (#23205): single GPU, distributed_ns not reachable; no regression only
  gguf     gguf_packed=True Qwen3-0.6B Q4_K_M loaded twice (#23209), LoRA trained on the second load
Records per-step losses, per-step wall time (cuda synchronized), peak allocated / reserved, engagement counters and
item micro checks (output sha256, peak delta, time) where the change is a pure function.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

WORDS = ("the of and to in is was for on as with by he at from his an were are which this be or has had not but "
         "first one their its new after who they have two also been other more all she time year can city state "
         "river music school family war world house water light number system people group under began").split()

ap = argparse.ArgumentParser()
ap.add_argument("--item", required = True)
ap.add_argument("--steps", type = int, default = 12)
ap.add_argument("--work", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"stage": "start", "item": a.item, "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_QAT")}}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


def sha(t):
    import torch
    t = t.detach().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16):
        t = t.view(torch.int16)
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()[:16]


log = io.StringIO()
try:
    import unsloth  # noqa: F401  (before transformers / trl)
    from unsloth import FastLanguageModel
    import torch
    import transformers
    import trl
    import peft
    import unsloth_zoo
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    res["unsloth_file"] = unsloth.__file__
    v = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
         "trl": trl.__version__, "peft": peft.__version__, "unsloth_zoo": unsloth_zoo.__version__,
         "python": sys.version.split()[0]}
    try:
        import torchao
        v["torchao"] = torchao.__version__
    except Exception as e:  # noqa: BLE001
        v["torchao"] = f"ERR {e}"[:100]
    try:
        v["device"] = torch.cuda.get_device_name(0)
        v["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    except Exception as e:  # noqa: BLE001
        v["device"] = f"ERR {e}"
    res["versions"] = v
    res["stage"] = "imported"
    dump()
    dev = torch.device("cuda")

    # ---- engagement hooks (installed before the model is built)
    counters = {}
    if a.item == "distill":
        from unsloth_zoo.fused_losses import fused_linear as fl
        real_ce = fl.fused_linear_cross_entropy
        counters["ce_grad_modes"] = []

        def recording(*args, **kwargs):
            counters["ce_grad_modes"].append(torch.is_grad_enabled())
            return real_ce(*args, **kwargs)

        fl.fused_linear_cross_entropy = recording
    if a.item == "fp8":
        import unsloth.models._qat_fp8_ste as f8
        counters["fast_path_checks"] = None
        if hasattr(f8, "_selective_checkpoint_active"):
            real_sac = f8._selective_checkpoint_active
            counters["fast_path_checks"] = 0
            counters["fast_path_taken"] = 0

            def sac():
                counters["fast_path_checks"] += 1
                r = real_sac()
                if not r:
                    counters["fast_path_taken"] += 1
                return r

            f8._selective_checkpoint_active = sac

    # ---- load
    t0 = time.perf_counter()
    attn = []
    if a.item == "gguf":
        for i in range(2):
            model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B-GGUF", gguf_file = "Qwen3-0.6B-Q4_K_M.gguf",
                                                           gguf_packed = True, max_seq_length = 512,
                                                           dtype = torch.bfloat16)
            impl = getattr(model.config, "_attn_implementation", None)
            try:
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
                registered = impl in ("eager", "sdpa") or impl in ALL_ATTENTION_FUNCTIONS
            except Exception as e:  # noqa: BLE001
                registered = f"ERR {e}"
            rec = {"load": i, "attn": impl, "registered": registered,
                   "packed_linears": sum(1 for m in model.modules() if type(m).__name__ == "UnslothGGUFLinear")}
            try:
                with torch.no_grad():
                    lg = model(**tok(["the city was first"], return_tensors = "pt").to(dev)).logits
                rec["forward_finite"] = bool(torch.isfinite(lg).all())
            except Exception as e:  # noqa: BLE001
                rec["forward_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            attn.append(rec)
            res["loads"] = attn
            dump()
            if i == 0:
                del model
                torch.cuda.empty_cache()
    else:
        model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 512, load_in_4bit = False,
                                                       dtype = torch.bfloat16)
    res["load_s"] = time.perf_counter() - t0
    pk = dict(r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
              target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
              use_gradient_checkpointing = "unsloth")
    if a.item == "distill":
        pk.update(qat_scheme = "int4", qat_distill = True)
    elif a.item == "fp8":
        pk.update(qat_scheme = "fp8-fp8")
    elif a.item == "int4":
        pk.update(qat_scheme = "int4")
    model = FastLanguageModel.get_peft_model(model, **pk)
    fq = [n for n, m in model.named_modules() if getattr(m, "weight_fake_quantizer", None) is not None]
    res["fake_quantized_linears"] = len(fq)
    res["lm_head_fake_quantized"] = any(n.endswith("lm_head") for n in fq)
    res["stage"] = "loaded"
    dump()

    # ---- micro checks of the pure functions the PRs changed (same inputs in every state)
    if a.item == "fp8":
        from torchao.quantization import PerRow
        import unsloth.models._qat_fp8_ste as f8
        g = torch.Generator(device = "cpu").manual_seed(0)
        x = (torch.randn(4096, 1024, generator = g) * 3).to(dev, torch.bfloat16)
        f8dt = torch.float8_e4m3fn
        with torch.no_grad():
            y = f8._Float8FakeQuantizeSTE.apply(x, f8dt, PerRow(), None, None)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_alloc = torch.cuda.memory_allocated()
            y = f8._Float8FakeQuantizeSTE.apply(x, f8dt, PerRow(), None, None)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base_alloc
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                s = time.perf_counter()
                for _ in range(20):
                    f8._Float8FakeQuantizeSTE.apply(x, f8dt, PerRow(), None, None)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - s) / 20 * 1e6)
        res["micro"] = {"sha": sha(y), "peak_delta_mib": peak / 2**20, "us_med": statistics.median(ts),
                        "us_all": ts, "shape": list(x.shape)}
        dump()
    if a.item == "int4" and os.environ.get("UNSLOTH_QAT_WEIGHT_MEMO") == "0":
        head = model.get_output_embeddings()
        q = getattr(head, "weight_fake_quantizer", None)
        if q is None:
            for n, m in model.named_modules():
                if n.endswith("lm_head") and getattr(m, "weight_fake_quantizer", None) is not None:
                    head, q = m, m.weight_fake_quantizer
        w = head.weight
        real_el = torch.empty_like
        n_el = [0]

        def counting(t, *args, **kwargs):
            if t is w:
                n_el[0] += 1
            return real_el(t, *args, **kwargs)

        with torch.no_grad():
            torch.empty_like = counting
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base_alloc = torch.cuda.memory_allocated()
                y = q(w)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base_alloc
            finally:
                torch.empty_like = real_el
            ysha = sha(y)
            del y
            ts = []
            for _ in range(3):
                torch.cuda.synchronize()
                s = time.perf_counter()
                yy = q(w)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - s) * 1e3)
                del yy
        res["micro"] = {"sha": ysha, "peak_delta_mib": peak / 2**20, "ms_all": ts, "ms_med": statistics.median(ts),
                        "row_block_empty_like": n_el[0], "w_shape": list(w.shape), "w_requires_grad": w.requires_grad,
                        "quantizer": type(q).__name__,
                        "note": "memo off: every call is a miss"}
        dump()

    # ---- train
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
                    gradient_accumulation_steps = 2, learning_rate = 2e-4, logging_steps = 1, seed = 3407,
                    report_to = "none", max_length = 512, dataset_text_field = "text",
                    optim = "muon" if a.item == "muon" else "adamw_torch",
                    lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True, save_strategy = "no",
                    dataloader_num_workers = 0, packing = False)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    res["optimizer"] = None
    res["stage"] = "training"
    dump()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with contextlib.redirect_stdout(log):
        trainer.train()
    torch.cuda.synchronize()
    res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
    res["optimizer"] = type(getattr(trainer.optimizer, "optimizer", trainer.optimizer)).__name__
    res["losses"] = {int(h["step"]): float(h["loss"]) for h in trainer.state.log_history if "loss" in h}
    res["finite_losses"] = bool(res["losses"]) and all(math.isfinite(x) for x in res["losses"].values())
    res["step_s"] = times
    timed = [times[s] for s in sorted(times) if s > 2]
    res["step_s_med"] = statistics.median(timed) if timed else None
    if a.item == "distill":
        try:
            from unsloth.models._qat_distill import qat_distill_stats
            st = qat_distill_stats()
            res["distill_stats"] = {k: (float(x) if hasattr(x, "item") else x) for k, x in st.items()}
        except Exception as e:  # noqa: BLE001
            res["distill_stats"] = {"error": repr(e)[:200]}
        modes = counters.get("ce_grad_modes") or []
        res["engage"] = {"ce_calls": len(modes), "ce_calls_grad_off": sum(1 for m in modes if not m)}
    elif a.item == "fp8":
        res["engage"] = {"fast_path_checks": counters.get("fast_path_checks"), "fast_path_taken": counters.get("fast_path_taken")}
    elif a.item == "int4":
        try:
            from unsloth.models._qat_weight_memo import qat_weight_memo_stats
            res["memo_stats"] = qat_weight_memo_stats()
        except Exception as e:  # noqa: BLE001
            res["memo_stats"] = {"error": repr(e)[:200]}
    res["stage"] = "done"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
res["log_tail"] = log.getvalue()[-1500:]
dump()
