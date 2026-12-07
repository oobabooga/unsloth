#!/usr/bin/env python3
"""RC4 cell for unsloth#22035 (one process, observes only, JSON via --out), Qwen3-4B 4-bit + LoRA r16 on gfx1151.
  train  QLoRA, fixed seed and data, N steps: per-step loss, bnb.matmul_4bit calls during training (fwd + bwd)
  kl     for_inference, batched decode with forced tokens (same inputs in every mode): logits of the shipped rule
         ("ship", twice for A/A) vs Unsloth dequantize ("deq", fused path off): max abs diff, mean KL, top-1 agree
  speed  greedy decode, ship vs deq, seconds + token match vs deq
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--phases", default = "train,kl,speed")
ap.add_argument("--model", default = "unsloth/Qwen3-4B-bnb-4bit")
ap.add_argument("--steps", type = int, default = 20)
ap.add_argument("--kl-batches", default = "8,16,32,64,128")
ap.add_argument("--kl-steps", type = int, default = 16)
ap.add_argument("--speed-batches", default = "32,64")
ap.add_argument("--gen-reps", type = int, default = 2)
ap.add_argument("--new-tokens", type = int, default = 64)
args = ap.parse_args()
res: dict = {"stage": "import"}


def dump():
    args.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")


def stage(n):
    res["stage"] = n
    dump()


try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    import bitsandbytes as bnb
    import unsloth_zoo
    import importlib.metadata as md
    from unsloth.kernels import utils as U

    dev = torch.device("cuda", 0)
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "bitsandbytes": bnb.__version__,
                       "bnb_dist": md.version("bitsandbytes"), "arch": torch.cuda.get_device_properties(0).gcnArchName,
                       "unsloth_file": unsloth.__file__, "zoo_file": unsloth_zoo.__file__,
                       "max_rows": U._BNB_GEMM_4BIT_MAX_ROWS,
                       "rocm_rule": list(getattr(U, "_BNB_GEMM_4BIT_ROCM_RULE", []) or [])}
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 1024, load_in_4bit = True,
                                                   dtype = torch.bfloat16)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], random_state = 0,
        use_gradient_checkpointing = "unsloth")
    res["device_rule"] = list(U._bnb_gemm_4bit_device_rule(dev))
    calls = {"fused": 0, "fused_gt16": 0, "grad": 0}
    _orig = bnb.matmul_4bit

    def counting(A, B, *a, **k):
        calls["fused"] += 1
        if A.numel() // A.shape[-1] > 16:
            calls["fused_gt16"] += 1
        if torch.is_grad_enabled():
            calls["grad"] += 1
        return _orig(A, B, *a, **k)

    bnb.matmul_4bit = counting
    U.bnb.matmul_4bit = counting
    phases = set(args.phases.split(","))

    if "train" in phases:
        stage("train")
        FastLanguageModel.for_training(model)
        g = torch.Generator().manual_seed(0)
        data = [torch.randint(100, 20000, (4, 256), generator = g) for _ in range(args.steps)]
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 2e-4)
        torch.manual_seed(0)
        calls.update(fused = 0, fused_gt16 = 0, grad = 0)
        losses = []
        t0 = time.perf_counter()
        for x in data:
            x = x.to(dev)
            out = model(input_ids = x, labels = x)
            out.loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(float(out.loss))
        torch.cuda.synchronize()
        res["train"] = {"losses": losses, "s": time.perf_counter() - t0, "calls": dict(calls)}
        # A no-grad eval forward at 64 rows x L (prefill-like) between steps, as an eval loop would run.
        calls.update(fused = 0, fused_gt16 = 0, grad = 0)
        with torch.no_grad():
            ev = float(model(input_ids = data[0].to(dev), labels = data[0].to(dev)).loss)
        res["train"]["eval_loss"] = ev
        res["train"]["eval_calls"] = dict(calls)
        dump()

    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = ["Write a short story about a lighthouse keeper who finds a message in a bottle.",
               "Explain how a refrigerator works to a ten year old.",
               "List five facts about the planet Mars and explain each one.",
               "Describe the water cycle in detail."]

    def set_mode(m):
        U._BNB_GEMM_4BIT_RULE.clear()
        U._BNB_GEMM_4BIT = False if m == "deq" else None

    if "kl" in phases:
        stage("kl")
        forced = tok("The quick brown fox jumps over the lazy dog while the sun sets slowly behind the hills",
                     add_special_tokens = False)["input_ids"]
        forced = (forced * 4)[: args.kl_steps]
        res["kl"] = []
        for B in [int(x) for x in args.kl_batches.split(",")]:
            enc = tok([prompts[i % len(prompts)] for i in range(B)], return_tensors = "pt", padding = True).to(dev)
            plen = enc["input_ids"].shape[1]

            def force(batch_id, ids):
                return [forced[min(len(ids) - plen, len(forced) - 1)]]

            logits, eng = {}, {}
            for m in ("deq", "ship", "ship2"):
                set_mode(m)
                calls.update(fused = 0, fused_gt16 = 0, grad = 0)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens = len(forced), min_new_tokens = len(forced),
                                       do_sample = False, use_cache = True, prefix_allowed_tokens_fn = force,
                                       output_logits = True, return_dict_in_generate = True)
                logits[m] = torch.stack([x.float() for x in g.logits], 1)  # B, T, V
                eng[m] = dict(calls)
            set_mode("ship")
            ref = torch.log_softmax(logits["deq"].double(), -1)
            row = {"B": B, "steps": len(forced), "engaged": eng}
            for m in ("ship", "ship2"):
                lp = torch.log_softmax(logits[m].double(), -1)
                kl = (ref.exp() * (ref - lp)).sum(-1)  # B, T
                row[m] = {"max_abs": float((logits[m] - logits["deq"]).abs().max()),
                          "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                          "top1": float((logits[m].argmax(-1) == logits["deq"].argmax(-1)).float().mean())}
            row["ship_vs_ship2_max_abs"] = float((logits["ship"] - logits["ship2"]).abs().max())
            res["kl"].append(row)
            del logits, ref
            torch.cuda.empty_cache()
            dump()

    if "speed" in phases:
        stage("speed")
        res["speed"] = []
        for B in [int(x) for x in args.speed_batches.split(",")]:
            enc = tok([prompts[i % len(prompts)] for i in range(B)], return_tensors = "pt", padding = True).to(dev)
            toks, samples, eng = {}, {"ship": [], "deq": []}, {}
            for rep in range(args.gen_reps + 1):
                for m in ("ship", "deq"):
                    set_mode(m)
                    calls.update(fused = 0, fused_gt16 = 0, grad = 0)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        g = model.generate(**enc, max_new_tokens = args.new_tokens,
                                           min_new_tokens = args.new_tokens, do_sample = False, use_cache = True)
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    eng[m] = dict(calls)
                    if rep == 0:
                        toks[m] = g[:, enc["input_ids"].shape[1]:].cpu()
                        continue
                    samples[m].append(dt)
            set_mode("ship")
            res["speed"].append({"B": B, "s": {k: statistics.median(v) for k, v in samples.items()},
                                 "s_all": samples, "engaged": eng,
                                 "tok_match_ship_vs_deq": float((toks["ship"] == toks["deq"]).float().mean())})
            dump()
    stage("done")
except Exception as e:  # noqa: BLE001
    res["error"] = repr(e)[:800]
    res["traceback"] = traceback.format_exc()[-3000:]
dump()
