#!/usr/bin/env python3
"""AW1 cells (one per process; JSON to --out, rewritten at every stage, nothing parsed from stdout).

  sft16   Qwen3-0.6B bf16 LoRA r16 SFT, 20 steps
  q4x     tiny random Qwen4-exp GGUF (built in-process by this arm's tests/test_gguf_packed_qwen4exp.py helpers),
          gguf_packed load via FastLanguageModel, LoRA r4, 6 AdamW steps (the probe counts block-compile lines)
  full    Qwen3-0.6B full fine-tune, --optim adamw_8bit or muon, 10 steps
  gen4    Qwen3-0.6B load_in_4bit, greedy generate 64 tokens twice (second one timed)
Per cell: s/step (median of steps after the first 2), losses, peak allocated / reserved GB.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import traceback

p = argparse.ArgumentParser()
p.add_argument("--cell", required = True, choices = ("sft16", "q4x", "full", "gen4", "srdiag", "srfull", "sqrtprobe"))
p.add_argument("--out", required = True)
p.add_argument("--steps", type = int, default = 10)
p.add_argument("--optim", default = "adamw_8bit")
p.add_argument("--model", default = "unsloth/Qwen3-0.6B")
p.add_argument("--checkout", default = None, help = "unsloth checkout (q4x reads its tests/ helpers)")
p.add_argument("--workdir", default = None)
args = p.parse_args()
res: dict = {"cell": args.cell, "argv": sys.argv[1:], "ok": False, "stage": "import"}
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def dump():
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok = True)
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1, default = str)


def stage(n):
    res["stage"] = n
    dump()


def versions():
    import torch, transformers, trl, peft, unsloth, unsloth_zoo
    res["versions"] = dict(torch = torch.__version__, hip = torch.version.hip, transformers = transformers.__version__,
                           trl = trl.__version__, peft = peft.__version__, unsloth = unsloth.__version__,
                           unsloth_zoo = unsloth_zoo.__version__, unsloth_file = unsloth.__file__,
                           zoo_file = unsloth_zoo.__file__, platform = sys.platform)
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        res["gpu"], res["arch"] = pr.name, getattr(pr, "gcnArchName", None)


def mem(prefix = ""):
    import torch
    res[prefix + "peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res[prefix + "peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)


def summarise(step_s, losses):
    res["step_s"] = [round(x, 4) for x in step_s]
    tail = step_s[2:] if len(step_s) > 3 else step_s
    res["s_per_step"] = round(statistics.median(tail), 4) if tail else None
    res["losses"] = losses
    res["finite"] = bool(losses) and all(math.isfinite(x) for x in losses)
    if losses:
        k = max(1, len(losses) // 4)
        res["loss_first"], res["loss_last"] = sum(losses[:k]) / k, sum(losses[-k:]) / k
        res["loss_decreased"] = res["loss_last"] < res["loss_first"]


def texts(tok, n = 256):
    import random
    rng = random.Random(0)
    out = []
    for _ in range(n):
        lines = []
        for _ in range(rng.randint(6, 16)):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            lines.append(f"Q: {a} plus {b}? A: {a + b}.")
        out.append(" ".join(lines) + (tok.eos_token or ""))
    return out


def train_sft(model, tok, optim, steps, lr):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    ds = Dataset.from_list([{"text": t} for t in texts(tok)])
    marks: list = []

    class Timer(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            torch.cuda.synchronize()
            marks.append(time.perf_counter())

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize()
            marks[-1] = time.perf_counter() - marks[-1]

    cfg = SFTConfig(dataset_text_field = "text", max_length = 512, per_device_train_batch_size = 4,
                    gradient_accumulation_steps = 1, warmup_steps = 2, max_steps = steps, learning_rate = lr,
                    logging_steps = 1, optim = optim, weight_decay = 0.0, lr_scheduler_type = "linear", seed = int(os.environ.get("AW2_SEED", "3407")),
                    data_seed = 3407,
                    output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), f"tr_{os.getpid()}"),
                    report_to = "none", save_strategy = "no", bf16 = True, dataset_num_proc = 1)
    diag = []

    class Diag(TrainerCallback):
        """AW1_DIAG=1: non-finite grads before / weights + optimizer state after the first optimizer steps."""
        def _scan(self, model, what):
            out = {}
            for n, q in model.named_parameters():
                t = q.grad if what == "grad" else q
                if t is not None and not torch.isfinite(t).all():
                    out[n] = [int((~torch.isfinite(t)).sum()), t.numel(), str(t.dtype)]
            return out

        def on_pre_optimizer_step(self, a, s, c, model = None, **k):
            if s.global_step < 3 and model is not None:
                diag.append({"step": s.global_step, "when": "pre", "grad_nonfinite": dict(list(self._scan(model, "grad").items())[:15]),
                             "weight_nonfinite": dict(list(self._scan(model, "w").items())[:15])})

        def on_optimizer_step(self, a, s, c, model = None, optimizer = None, **k):
            if s.global_step < 3 and model is not None:
                rec = {"step": s.global_step, "when": "post", "weight_nonfinite": dict(list(self._scan(model, "w").items())[:15])}
                try:
                    o = optimizer
                    while hasattr(o, "optimizer") and o.optimizer is not o:
                        rec.setdefault("wrappers", []).append(type(o).__module__ + "." + type(o).__name__)
                        o = o.optimizer
                    rec["inner"] = type(o).__module__ + "." + type(o).__name__
                    rec["counters"] = {x: getattr(o, x) for x in dir(o) if x.startswith("_unsloth_sr_") and isinstance(getattr(o, x), int)}
                    rec["lr"] = [g.get("lr") for g in o.param_groups][:4]
                    rec["group_keys"] = sorted({k2 for g in o.param_groups for k2 in g if k2 != "params"})
                    bad_state = {}
                    names = {id(q): n for n, q in model.named_parameters()}
                    for q, st in o.state.items():
                        for kk, v in st.items():
                            if torch.is_tensor(v) and v.is_floating_point() and not torch.isfinite(v).all():
                                bad_state[f"{names.get(id(q), '?')}.{kk}"] = [int((~torch.isfinite(v)).sum()), v.numel(), str(v.dtype)]
                    rec["state_nonfinite"] = dict(list(bad_state.items())[:15])
                    rec["state_dtypes"] = sorted({f"{kk}:{v.dtype}" for st in o.state.values() for kk, v in st.items() if torch.is_tensor(v)})
                    elems = {}
                    for n2, q2 in model.named_parameters():
                        if len(elems) >= 6 or torch.isfinite(q2).all():
                            continue
                        idx = (~torch.isfinite(q2)).nonzero()[:4].tolist()
                        st2 = o.state.get(q2, {})
                        rows = []
                        for ix in idx:
                            t = tuple(ix)
                            r2 = {"idx": ix, "w": float(q2.detach()[t])}
                            if q2.grad is not None:
                                r2["g"] = float(q2.grad[t])
                            for kk in ("exp_avg", "exp_avg_sq"):
                                v2 = st2.get(kk) if isinstance(st2, dict) else None
                                if torch.is_tensor(v2) and v2.shape == q2.shape:
                                    r2[kk] = float(v2[t])
                            rows.append(r2)
                        g2 = q2.grad
                        if g2 is not None:
                            nz = g2.float().abs()
                            nz = nz[nz > 0]
                            gmin = float(nz.min()) if nz.numel() else None
                            n_tiny = int(((g2.float().abs() > 0) & (g2.float().abs() < 3.5e-18)).sum())
                        else:
                            gmin, n_tiny = None, None
                        elems[n2] = {"rows": rows, "grad_absmin_nonzero": gmin, "n_grad_below_3.5e-18": n_tiny}
                    rec["bad_elements"] = elems
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)[:400]
                diag.append(rec)
                res["diag"] = diag
                dump()

    cbs = [Timer()] + ([Diag()] if os.environ.get("AW1_DIAG") == "1" else [])
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg,
                         callbacks = cbs)
    res["optimizer_class"] = None
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    trainer.train()
    res["train_s"] = round(time.time() - t, 1)
    try:
        opt = trainer.optimizer
        res["optimizer_class"] = type(getattr(opt, "optimizer", opt)).__module__ + "." + type(getattr(opt, "optimizer", opt)).__name__
    except Exception:  # noqa: BLE001
        pass
    mem()
    losses = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]
    summarise([float(x) for x in marks], losses)


def cell_sft16():
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 512, dtype = torch.bfloat16,
                                                   load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 3407)
    train_sft(model, tok, "adamw_torch", args.steps, 2e-4)
    res["ok"] = bool(res["finite"])


def cell_full():
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 512, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    train_sft(model, tok, args.optim, args.steps, 2e-5 if args.optim != "muon" else 2e-3)
    res["ok"] = bool(res["finite"])


def cell_gen4():
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    torch.cuda.reset_peak_memory_stats()
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 512, load_in_4bit = True)
    try:
        import bitsandbytes as bnb
        res["bnb"] = getattr(bnb, "__version__", None)
        res["n_4bit_linear"] = sum(1 for m in model.modules() if isinstance(m, bnb.nn.Linear4bit))
    except Exception as e:  # noqa: BLE001
        res["bnb_error"] = repr(e)[:300]
    FastLanguageModel.for_inference(model)
    prompt = tok(["Q: 12 plus 30? A: 42. Q: 21 plus 13? A:"], return_tensors = "pt").to("cuda")
    gens = []
    for i in range(2):
        stage(f"generate{i}")
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            g = model.generate(**prompt, max_new_tokens = 64, min_new_tokens = 64, do_sample = False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        new = g[0, prompt["input_ids"].shape[1]:].tolist()
        gens.append({"s": round(dt, 3), "n": len(new), "tok_s": round(len(new) / dt, 2), "tokens": new})
    res["gens"] = gens
    res["gen_tok_s"] = gens[-1]["tok_s"]
    res["gen_text"] = tok.decode(gens[-1]["tokens"], skip_special_tokens = True)[:300]
    res["deterministic"] = gens[0]["tokens"] == gens[1]["tokens"]
    mem()
    res["ok"] = gens[-1]["n"] > 0


def cell_q4x():
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    from unsloth.models import gguf_packed as gp
    versions()
    stage("build_gguf")
    sys.path.insert(0, os.path.join(args.checkout, "tests"))
    import test_gguf_packed_qwen4exp as T
    from pathlib import Path
    work = Path(args.workdir or os.path.dirname(os.path.abspath(args.out))) / "q4x_gguf"
    work.mkdir(parents = True, exist_ok = True)
    config, model0, state, tensors = T._build()
    kv, _ = T._metadata(config, model0)
    kv = dict(kv)
    tokens = list(kv["tokenizer.ggml.tokens"][1])
    tokens[3:6] = ["a", "b", "ab"]
    kv["tokenizer.ggml.tokens"] = ("astr", tokens)
    kv["tokenizer.ggml.merges"] = ("astr", ["a b"])
    paths = T._write_split(work, kv, tensors)
    del model0, state
    stage("load")
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(str(work), gguf_file = os.path.basename(paths[0]),
                                                   max_seq_length = 64)
    res["load_s"] = round(time.time() - t, 1)
    res["packed"] = bool(gp.is_gguf_packed_model(model))
    model = FastLanguageModel.get_peft_model(model, r = 4, lora_alpha = 8,
                                             target_modules = ["q_proj", "o_proj", "in_proj_qkv", "out_proj", "down_proj"],
                                             random_state = 3407)
    res["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-2)
    ids = T._ids().to("cuda")
    model.train()
    stage("train")
    torch.cuda.reset_peak_memory_stats()
    step_s, losses = [], []
    for _ in range(args.steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        step_s.append(time.perf_counter() - t)
        losses.append(float(loss))
        dump()
    mem()
    summarise(step_s, losses)
    res["ok"] = bool(res["finite"]) and res["packed"]


def cell_srdiag():
    """Unsloth's bf16 stochastic-rounding Triton kernels on this device, against float32 references."""
    import torch
    import unsloth  # noqa: F401
    from unsloth.optimizers import bf16_stochastic_rounding as sr
    versions()
    stage("kernels")
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    n = 5000
    d: dict = {"fused_enabled": sr._fused_enabled(), "triton_ok": sr._triton_ok(dev)}
    seeds = {"s1": 1, "s2^31+5": (1 << 31) + 5, "s2^40": 1 << 40, "s2^62+7": (1 << 62) + 7}

    def rep(name, got, ref, ulp_ref):
        got = got.float().cpu()
        ref = ref.float().cpu()
        bad = ~torch.isfinite(got)
        err = (got - ref).abs()
        ulp = ulp_ref.float().cpu().abs().clamp_min(1e-30) * 2 ** -7
        d[name] = {"nan_or_inf": int(bad.sum()), "max_err_ulps": float((err[~bad] / ulp[~bad]).max()) if (~bad).any() else None,
                   "sample_got": got[:4].tolist(), "sample_ref": ref[:4].tolist()}

    x = torch.randn(n, generator = g) * 3
    for sn, seed in seeds.items():
        try:
            dst = torch.empty(n, dtype = torch.bfloat16, device = dev)
            sr._round_kernel[sr._grid(n)](dst, x.to(dev), n, seed, BLOCK = sr._BLOCK, enable_fp_fusion = False)
            torch.cuda.synchronize()
            rep(f"round_{sn}", dst, x, x)
        except Exception as e:  # noqa: BLE001
            d[f"round_{sn}"] = {"error": repr(e)[:400]}
        try:
            p0 = (torch.randn(n, generator = g) * 0.05).to(torch.bfloat16)
            u = torch.randn(n, generator = g).to(torch.bfloat16)
            P = p0.to(dev).clone()
            sr._muon_kernel[sr._grid(n)](P, u.to(dev), n, seed, 0, 0.999, -2e-3, BLOCK = sr._BLOCK, enable_fp_fusion = False)
            torch.cuda.synchronize()
            ref = p0.float() * 0.999 + -2e-3 * u.float()
            rep(f"muon_{sn}", P, ref, ref)
        except Exception as e:  # noqa: BLE001
            d[f"muon_{sn}"] = {"error": repr(e)[:400]}
        try:
            p0 = (torch.randn(n, generator = g) * 0.05).to(torch.bfloat16)
            gr = (torch.randn(n, generator = g) * 0.01).to(torch.bfloat16)
            P, G = p0.to(dev).clone(), gr.to(dev)
            M = torch.zeros(n, dtype = torch.bfloat16, device = dev)
            V = torch.zeros(n, dtype = torch.bfloat16, device = dev)
            lr, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8
            sr._adamw_kernel[sr._grid(n)](P, G, M, V, n, seed, 0, 1.0, 1 - b1, b2, 1 - b2, -lr / (1 - b1),
                                          (1 - b2) ** 0.5, eps, BLOCK = sr._BLOCK, enable_fp_fusion = False)
            torch.cuda.synchronize()
            m = (1 - b1) * gr.float()
            v = (1 - b2) * gr.float() ** 2
            ref = p0.float() - lr / (1 - b1) * m / (v.sqrt() / (1 - b2) ** 0.5 + eps)
            rep(f"adamw_{sn}", P, ref, ref)
            rep(f"adamw_m_{sn}", M, m, m)
            rep(f"adamw_v_{sn}", V, v, v)
        except Exception as e:  # noqa: BLE001
            d[f"adamw_{sn}"] = {"error": repr(e)[:400]}
    stage("optimizer")
    for kind in ("adamw", "muon"):
        try:
            torch.manual_seed(0)
            ws = [torch.nn.Parameter((torch.randn(64, 96) * 0.05).to(torch.bfloat16).to(dev)) for _ in range(3)]
            ref = [torch.nn.Parameter(w.detach().float().clone()) for w in ws]
            if kind == "adamw":
                opt = torch.optim.AdamW(ws, lr = 1e-3)
                ropt = torch.optim.AdamW(ref, lr = 1e-3)
            else:
                from unsloth.optimizers.muon import UnslothMuon
                opt = UnslothMuon(ws, lr = 2e-3)
                ropt = None
            k = sr.enable_bf16_stochastic_rounding(opt, verbose = False)
            for _ in range(3):
                for w, r in zip(ws, ref):
                    gg = torch.randn(w.shape, device = dev) * 0.01
                    w.grad = gg.to(torch.bfloat16)
                    r.grad = gg.to(torch.bfloat16).float()
                opt.step()
                if ropt is not None:
                    ropt.step()
            torch.cuda.synchronize()
            rec = {"covered": k, "nan_or_inf": int(sum((~torch.isfinite(w.float())).sum() for w in ws)),
                   "counters": {a: getattr(opt, a) for a in dir(opt) if a.startswith("_unsloth_sr_") and isinstance(getattr(opt, a), int)}}
            if ropt is not None:
                rec["max_abs_vs_fp32"] = float(max((w.float() - r).abs().max() for w, r in zip(ws, ref)))
            d[f"opt_{kind}"] = rec
        except Exception as e:  # noqa: BLE001
            d[f"opt_{kind}"] = {"error": repr(e)[:600], "tb": traceback.format_exc()[-1500:]}
    res["srdiag"] = d
    res["ok"] = True


def cell_srfull():
    """Real Qwen3-0.6B full FT grads: which weights does the fused stochastic-rounding AdamW turn non-finite?"""
    import torch
    from unsloth import FastLanguageModel
    from unsloth.optimizers import bf16_stochastic_rounding as sr
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 512, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = True)
    batch = tok(texts(tok, 4), return_tensors = "pt", padding = True, truncation = True, max_length = 256).to("cuda")
    model.train()
    out = model(**batch, labels = batch["input_ids"])
    out.loss.backward()
    named = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    d: dict = {"loss": float(out.loss), "n_params": len(named),
               "grad_dtypes": sorted({str(p.grad.dtype) for _, p in named}),
               "grad_nonfinite": [n for n, p in named if not torch.isfinite(p.grad).all()][:10],
               "noncontig_grads": [n for n, p in named if not p.grad.is_contiguous()][:10],
               "tied": bool(model.get_input_embeddings().weight is model.get_output_embeddings().weight)}
    stage("single_kernel")
    bad_single = {}
    for n, p in named:
        P = p.detach().clone()
        M = torch.zeros_like(P)
        V = torch.zeros_like(P)
        G = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
        nn_ = P.numel()
        sr._adamw_kernel[sr._grid(nn_)](P, G, M, V, nn_, 12345, 0, 1.0, 0.1, 0.999, 0.001, -0.0 / 0.1, 0.001 ** 0.5,
                                         1e-8, BLOCK = sr._BLOCK, enable_fp_fusion = False)
        torch.cuda.synchronize()
        k = int((~torch.isfinite(P)).sum()) + int((~torch.isfinite(M)).sum()) + int((~torch.isfinite(V)).sum())
        if k:
            bad_single[n] = {"nonfinite": k, "numel": nn_, "P": int((~torch.isfinite(P)).sum()),
                             "M": int((~torch.isfinite(M)).sum()), "V": int((~torch.isfinite(V)).sum()),
                             "grad_absmax": float(p.grad.float().abs().max()), "grad_zero_frac": float((p.grad == 0).float().mean())}
        del P, M, V
    d["single_lr0_nonfinite"] = bad_single
    stage("optimizer")
    for lr in (0.0, 2e-5):
        clones = [torch.nn.Parameter(p.detach().clone()) for _, p in named]
        for c, (_, p) in zip(clones, named):
            c.grad = p.grad.clone()
        opt = torch.optim.AdamW(clones, lr = lr, weight_decay = 0.0)
        cov = sr.enable_bf16_stochastic_rounding(opt, verbose = False)
        opt.step()
        torch.cuda.synchronize()
        bad = {named[i][0]: int((~torch.isfinite(c)).sum()) for i, c in enumerate(clones) if not torch.isfinite(c).all()}
        badm = {named[i][0]: [int((~torch.isfinite(opt.state[c]["exp_avg"])).sum()), int((~torch.isfinite(opt.state[c]["exp_avg_sq"])).sum())]
                for i, c in enumerate(clones) if c in opt.state and (not torch.isfinite(opt.state[c]["exp_avg"]).all() or not torch.isfinite(opt.state[c]["exp_avg_sq"]).all())}
        d[f"opt_lr{lr}"] = {"covered": cov, "nonfinite_params": dict(list(bad.items())[:20]), "n_bad": len(bad),
                            "nonfinite_state": dict(list(badm.items())[:20]),
                            "counters": {a: getattr(opt, a) for a in dir(opt) if a.startswith("_unsloth_sr_") and isinstance(getattr(opt, a), int)}}
        del clones, opt
        torch.cuda.empty_cache()
        dump()
    res["srfull"] = d
    res["ok"] = True


def cell_sqrtprobe():
    """Triton sqrt / sqrt_rn on float32 subnormals (and the generated code), then this arm's one-pass AdamW kernel
    at lr = 0 with tiny gradients."""
    import torch
    import triton
    import triton.language as tl
    res["triton"] = triton.__version__
    res["triton_file"] = triton.__file__
    stage("sqrt")

    @triton.jit
    def _k(X, A, B, C, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        x = tl.load(X + i, m, other = 1.0)
        tl.store(A + i, tl.sqrt_rn(x), m)
        tl.store(B + i, tl.sqrt(x), m)
        tl.store(C + i, x * 1.0, m)

    xs = [0.0, 1e-45, 1e-42, 1e-40, 1e-39, 5e-39, 1.0e-38, 1.17e-38, 1.18e-38, 1.2e-38, 1e-37, 1e-20, 1.0, 2.0, 4.0]
    X = torch.tensor(xs, dtype = torch.float32, device = "cuda")
    A, B, C = torch.empty_like(X), torch.empty_like(X), torch.empty_like(X)
    ck = _k[(1,)](X, A, B, C, X.numel(), BLOCK = 16)
    torch.cuda.synchronize()
    ref = torch.tensor(xs, dtype = torch.float64).sqrt()
    res["sqrt"] = [{"x": x, "sqrt_rn": float(a), "sqrt": float(b), "x_times_1": float(c), "torch_gpu": float(t), "ref": float(r)}
                   for x, a, b, c, t, r in zip(xs, A.cpu(), B.cpu(), C.cpu(), X.sqrt().cpu(), ref)]
    try:
        asm = getattr(ck, "asm", {}) or {}
        ll = asm.get("llir", "")
        gcn = asm.get("amdgcn", "")
        res["llir_hits"] = [ln.strip()[:240] for ln in ll.splitlines()
                            if re.search(r"sqrt|denormal|attributes #|fdiv|rsq|fcmp|select", ln)][:60]
        res["amdgcn_hits"] = [ln.strip()[:200] for ln in gcn.splitlines()
                              if re.search(r"sqrt|rsq|denorm|v_cmp|v_cndmask|ldexp|class|s_setreg|v_mul_f32|v_fma", ln)][:120]
        res["amdgcn_len"] = len(gcn)
    except Exception as e:  # noqa: BLE001
        res["asm_error"] = repr(e)[:300]
    dump()
    stage("adamw_kernel")
    from unsloth.optimizers import bf16_stochastic_rounding as sr
    versions()
    gs = [0.0, 1e-20, 1e-19, 1e-18, 3e-18, 1e-17, 1e-15, 1e-3]
    out = {}
    for gdt in (torch.bfloat16, torch.float32):
        n = len(gs)
        P = torch.full((n,), 0.01, dtype = torch.bfloat16, device = "cuda")
        G = torch.tensor(gs, dtype = gdt, device = "cuda")
        M = torch.zeros(n, dtype = torch.bfloat16, device = "cuda")
        V = torch.zeros(n, dtype = torch.bfloat16, device = "cuda")
        try:
            kk = sr._adamw_kernel[sr._grid(n)](P, G, M, V, n, 1 << 40, 0, 1.0, 0.1, 0.999, 0.001, -0.0, 0.001 ** 0.5, 1e-8,
                                              BLOCK = sr._BLOCK, enable_fp_fusion = False)
            torch.cuda.synchronize()
            out[str(gdt)] = [{"g": g, "p": float(p), "m": float(m), "v": float(v)}
                             for g, p, m, v in zip(G.float().cpu().tolist(), P.float().cpu(), M.float().cpu(), V.float().cpu())]
            if gdt is torch.bfloat16:
                gcn = (getattr(kk, "asm", {}) or {}).get("amdgcn", "")
                res["adamw_amdgcn_hits"] = [ln.strip()[:200] for ln in gcn.splitlines()
                                            if re.search(r"sqrt|rsq|denorm|ldexp|class|s_setreg", ln)][:60]
        except Exception as e:  # noqa: BLE001
            out[str(gdt)] = {"error": repr(e)[:400]}
    res["adamw_lr0"] = out
    res["has_sqrt_helper"] = hasattr(sr, "_sqrt_rn")
    try:
        sr._TRITON_OK.clear()
        res["triton_ok"] = bool(sr._triton_ok(torch.device("cuda", 0)))
    except Exception as e:  # noqa: BLE001
        res["triton_ok_error"] = repr(e)[:300]
    res["ok"] = True


try:
    {"sqrtprobe": cell_sqrtprobe, "srfull": cell_srfull, "srdiag": cell_srdiag, "sft16": cell_sft16, "q4x": cell_q4x, "full": cell_full, "gen4": cell_gen4}[args.cell]()
    res["stage"] = "done"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
sys.stdout.flush()
os._exit(0)
