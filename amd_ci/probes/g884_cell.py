#!/usr/bin/env python3
"""G884 cell (one process, observes only, JSON via --out): bitsandbytes fused 4-bit GEMM (bnb.matmul_4bit, the call
fast_linear_forward makes) vs Unsloth's dequantize + GEMM (fast_dequantize + torch.matmul) on this GPU.
  micro  Qwen3-4B / 8B projection shapes (nf4, blocksize 64, double quant), M rows x bf16/fp16: interleaved timing
         with A/A arms (D, F, D2, F2), peak memory delta, max error vs an fp32 dequant reference
  e2e    Qwen3-4B 4-bit + LoRA r16, for_inference, batched greedy decode: gfx1151 row limit 16 (shipped) vs 16 again
         (A/A) vs a raised limit, plus a prefill forward per limit; engagement = fused calls with rows > 16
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
ap.add_argument("--phases", default = "micro,e2e")
ap.add_argument("--rows", default = "2,8,12,16,17,32,64,128,256,384,512")
ap.add_argument("--reps", type = int, default = 7)
ap.add_argument("--model", default = "unsloth/Qwen3-4B-bnb-4bit")
ap.add_argument("--batches", default = "12,16,32,64,128")
ap.add_argument("--limits", default = "ship,shipb")
ap.add_argument("--gen-reps", type = int, default = 3)
ap.add_argument("--new-tokens", type = int, default = 64)
args = ap.parse_args()
res: dict = {"stage": "import"}


def dump():
    args.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")


def stage(n):
    res["stage"] = n
    dump()


SHAPES = {
    "4b": {"q": (4096, 2560), "kv": (1024, 2560), "o": (2560, 4096), "gate_up": (9728, 2560), "down": (2560, 9728)},
    "8b": {"q": (4096, 4096), "kv": (1024, 4096), "o": (4096, 4096), "gate_up": (12288, 4096), "down": (4096, 12288)},
}
PER_LAYER = {"q": 1, "kv": 2, "o": 1, "gate_up": 2, "down": 1}

try:
    import unsloth  # noqa: F401
    import torch
    import bitsandbytes as bnb
    import bitsandbytes.functional as F
    import unsloth_zoo
    import importlib.metadata as md
    from unsloth.kernels import utils as U

    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "bitsandbytes": bnb.__version__,
                       "bnb_dist": md.version("bitsandbytes"), "bnb_file": bnb.__file__,
                       "arch": torch.cuda.get_device_properties(0).gcnArchName, "device": torch.cuda.get_device_name(0),
                       "unsloth_file": unsloth.__file__, "zoo_file": unsloth_zoo.__file__,
                       "other_rule": list(U._BNB_GEMM_4BIT_OTHER_RULE), "max_rows": U._BNB_GEMM_4BIT_MAX_ROWS}
    try:
        from bitsandbytes.cextension import lib as _lib
        res["versions"]["bnb_lib"] = str(getattr(_lib, "_name", None) or getattr(getattr(_lib, "_lib", None), "_name", None))
    except Exception as e:  # noqa: BLE001
        res["versions"]["bnb_lib"] = repr(e)[:200]
    try:
        from bitsandbytes.backends.cuda import ops as _ops
        res["versions"]["bnb_has_use_custom_fn"] = hasattr(_ops, "_gemm_4bit_use_custom_fn")
    except Exception as e:  # noqa: BLE001
        _ops = None
        res["versions"]["bnb_has_use_custom_fn"] = repr(e)[:200]
    dev = torch.device("cuda", 0)

    def bnb_choice(M, N, K, dt):
        try:
            return bool(_ops._gemm_4bit_use_custom_fn(0, dt, M, N, K))
        except Exception as e:  # noqa: BLE001
            return repr(e)[:80]

    def timed(fn, iters):
        s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters * 1e3  # us

    def peak_delta(fn):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        r = fn()
        torch.cuda.synchronize()
        d = torch.cuda.max_memory_allocated() - base
        del r
        return d

    if "micro" in args.phases:
        stage("micro")
        res["micro"] = []
        rows = [int(x) for x in args.rows.split(",")]
        torch.manual_seed(0)
        for dt in (torch.bfloat16, torch.float16):
            for model, shapes in SHAPES.items():
                for name, (N, K) in shapes.items():
                    W0 = (torch.randn(N, K, device = dev, dtype = torch.float32) * 0.02).to(dt)
                    Wq, qs = F.quantize_4bit(W0, blocksize = 64, compress_statistics = True, quant_type = "nf4")
                    ref_w = F.dequantize_4bit(Wq, qs).float()
                    del W0
                    for M in rows:
                        cell = {"dtype": str(dt).split(".")[-1], "model": model, "proj": name, "N": N, "K": K, "M": M,
                                "bnb_custom": bnb_choice(M, N, K, dt)}
                        try:
                            X = torch.randn(M, 1, K, device = dev, dtype = dt)
                            ref = X.float() @ ref_w.t()

                            def fused():
                                return bnb.matmul_4bit(X, Wq.t(), quant_state = qs)

                            def deq():
                                Wd = U.fast_dequantize(Wq.t(), qs, use_global_buffer = True, dtype = dt)
                                return torch.matmul(X, Wd)

                            def deq_noglobal():
                                Wd = U.fast_dequantize(Wq.t(), qs, use_global_buffer = False, dtype = dt)
                                return torch.matmul(X, Wd)

                            of, od = fused(), deq()
                            scale = ref.abs().max().item()
                            cell["err_fused"] = (of.float() - ref).abs().max().item()
                            cell["err_deq"] = (od.float() - ref).abs().max().item()
                            cell["ref_absmax"] = scale
                            cell["finite_fused"] = bool(torch.isfinite(of).all())
                            del of, od
                            cell["mem_fused"] = peak_delta(fused)
                            cell["mem_deq_global"] = peak_delta(deq)
                            cell["mem_deq_noglobal"] = peak_delta(deq_noglobal)
                            # Size iterations to ~20 ms per rep.
                            one = max(timed(fused, 3), timed(deq, 3), 1.0)
                            iters = max(3, min(200, int(20000 / one)))
                            arms = {"D": deq, "F": fused, "D2": deq, "F2": fused}
                            t = {k: [] for k in arms}
                            for _ in range(args.reps):
                                for k, fn in arms.items():
                                    t[k].append(timed(fn, iters))
                            med = {k: statistics.median(v) for k, v in t.items()}
                            cell["us"] = med
                            cell["spread"] = {k: (max(v) - min(v)) / statistics.median(v) for k, v in t.items()}
                            cell["aa_D"] = abs(med["D"] - med["D2"]) / med["D"]
                            cell["aa_F"] = abs(med["F"] - med["F2"]) / med["F"]
                            d = statistics.median(t["D"] + t["D2"])
                            f = statistics.median(t["F"] + t["F2"])
                            cell["us_deq"], cell["us_fused"], cell["speedup"] = d, f, d / f
                            cell["iters"] = iters
                            del X, ref
                        except Exception as e:  # noqa: BLE001
                            cell["error"] = repr(e)[:400]
                            cell["traceback"] = traceback.format_exc()[-1200:]
                        res["micro"].append(cell)
                        dump()
                    del Wq, qs, ref_w
                    torch.cuda.empty_cache()

    if "e2e" in args.phases:
        stage("e2e_load")
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 1024, load_in_4bit = True,
                                                       dtype = torch.bfloat16)
        model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], random_state = 0)
        FastLanguageModel.for_inference(model)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        calls = {"fused_gt16": 0, "fused": 0}
        _orig = bnb.matmul_4bit

        def counting(A, B, *a, **k):
            calls["fused"] += 1
            if A.numel() // A.shape[-1] > 16:
                calls["fused_gt16"] += 1
            return _orig(A, B, *a, **k)

        bnb.matmul_4bit = counting
        U.bnb.matmul_4bit = counting

        shipped_rule = U._bnb_gemm_4bit_device_rule(dev)
        res["shipped_rule"] = list(shipped_rule)

        def set_limit(lab):
            U._BNB_GEMM_4BIT_RULE.clear()
            if lab.startswith("ship"):
                return
            U._BNB_GEMM_4BIT_OTHER_RULE = (int(lab.rstrip("b")), True, False)
            U._BNB_GEMM_4BIT_RULE[dev.index] = U._BNB_GEMM_4BIT_OTHER_RULE

        prompts = ["Write a short story about a lighthouse keeper who finds a message in a bottle.",
                   "Explain how a refrigerator works to a ten year old.",
                   "List five facts about the planet Mars and explain each one.",
                   "Describe the water cycle in detail."]
        stage("e2e")
        res["e2e"] = {"gen": [], "prefill": []}
        limits = [x for x in args.limits.split(",") if x]
        for B in [int(x) for x in args.batches.split(",")]:
            enc = tok([prompts[i % len(prompts)] for i in range(B)], return_tensors = "pt", padding = True).to(dev)
            toks = {}
            samples = {lab: [] for lab in limits}
            pre = {lab: [] for lab in limits}
            eng = {}
            for rep in range(args.gen_reps + 1):
                for lab in limits:
                    set_limit(lab)
                    calls.update(fused = 0, fused_gt16 = 0)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        g = model.generate(**enc, max_new_tokens = args.new_tokens, min_new_tokens = args.new_tokens,
                                           do_sample = False, use_cache = True)
                    torch.cuda.synchronize()
                    dt_s = time.perf_counter() - t0
                    eng[lab] = dict(calls)
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    with torch.no_grad():
                        model(**enc)
                    torch.cuda.synchronize()
                    pt = time.perf_counter() - t1
                    if rep == 0:
                        toks[lab] = g[:, enc["input_ids"].shape[1]:].cpu()
                        continue
                    samples[lab].append(dt_s)
                    pre[lab].append(pt)
            row = {"B": B, "prompt_len": int(enc["input_ids"].shape[1]), "new_tokens": args.new_tokens,
                   "s": {k: statistics.median(v) for k, v in samples.items()},
                   "s_all": samples, "prefill_s": {k: statistics.median(v) for k, v in pre.items()},
                   "engaged": eng,
                   "tok_match_vs_16": {k: float((toks[k] == toks[limits[0]]).float().mean()) for k in toks}}
            row["tok_per_s"] = {k: B * args.new_tokens / v for k, v in row["s"].items()}
            res["e2e"]["gen"].append(row)
            dump()
    stage("done")
except Exception as e:  # noqa: BLE001
    res["error"] = repr(e)[:800]
    res["traceback"] = traceback.format_exc()[-3000:]
dump()
