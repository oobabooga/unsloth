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
import statistics
import sys
import time
import traceback

p = argparse.ArgumentParser()
p.add_argument("--cell", required = True, choices = ("sft16", "qlora", "dora", "moe", "moecold", "q4x", "full", "gen4", "srdiag", "srfull"))
p.add_argument("--out", required = True)
p.add_argument("--steps", type = int, default = 10)
p.add_argument("--optim", default = "adamw_8bit")
p.add_argument("--model", default = "unsloth/Qwen3-0.6B")
p.add_argument("--checkout", default = None, help = "unsloth checkout (q4x reads its tests/ helpers)")
p.add_argument("--workdir", default = None)
p.add_argument("--shape", default = "tiny", choices = ("tiny", "q30"))
p.add_argument("--gen-check", action = "store_true", help = "q4x: after training, greedy decode with use_cache True vs False")
p.add_argument("--offload", default = None, help = "q4x: offload_layers value (e.g. auto); also gguf_packed=True")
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
                    logging_steps = 1, optim = optim, weight_decay = 0.0, lr_scheduler_type = "linear", seed = 3407,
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
    res["grad_norms"] = [None if h.get("grad_norm") is None else float(h["grad_norm"]) for h in trainer.state.log_history if "loss" in h]
    summarise([float(x) for x in marks], losses)


def cell_sft16():
    import torch
    from unsloth import FastLanguageModel
    versions()
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 512, dtype = torch.bfloat16,
                                                   load_in_4bit = args.cell == "qlora")
    kw = {"use_dora": True} if args.cell == "dora" else {}
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 3407, **kw)
    res["trainable"] = sum(q.numel() for q in model.parameters() if q.requires_grad)
    res["n_dora_magnitude"] = sum(1 for n, _ in model.named_parameters() if "lora_magnitude_vector" in n)
    train_sft(model, tok, "adamw_torch", args.steps, 2e-4)
    res["ok"] = bool(res["finite"])


def cell_moe():
    """Tiny random Qwen3-MoE (64 experts, top 4, 2 layers), LoRA on attention + experts."""
    import torch
    from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    versions()
    stage("build")
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tiny_moe")
    if not os.path.isfile(os.path.join(d, "config.json")):
        cfg = Qwen3MoeConfig(vocab_size = 151936, hidden_size = 256, intermediate_size = 512, moe_intermediate_size = 128,
                             num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64,
                             num_experts = 64, num_experts_per_tok = 4, max_position_embeddings = 2048,
                             tie_word_embeddings = True, decoder_sparse_step = 1, mlp_only_layers = [])
        torch.manual_seed(0)
        m0 = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
        m0.save_pretrained(d)
        AutoTokenizer.from_pretrained(args.model).save_pretrained(d)
        del m0
    stage("load")
    model, tok = FastLanguageModel.from_pretrained(d, max_seq_length = 512, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 3407)
    res["trainable"] = sum(q.numel() for q in model.parameters() if q.requires_grad)
    res["trainable_names"] = sorted({n.split(".")[-2] if n.endswith(".weight") else n.split(".")[-1]
                                     for n, q in model.named_parameters() if q.requires_grad})[:20]
    res["expert_lora"] = sum(1 for n, q in model.named_parameters() if q.requires_grad and "experts" in n)
    try:
        from unsloth_zoo.temporary_patches import moe_utils as mu
        res["moe_backend"] = mu.select_moe_backend()
    except Exception as e:  # noqa: BLE001
        res["moe_backend"] = "error: " + repr(e)[:200]
    res["dynamo_disabled"] = os.environ.get("TORCHDYNAMO_DISABLE")
    train_sft(model, tok, "adamw_torch", args.steps, 1e-3)
    try:
        import torch._dynamo.utils as du
        res["dynamo_counters"] = {k: dict(v) for k, v in du.counters.items() if k in ("graph_break", "stats", "unique_graphs", "frames")}
        res["graph_break_count"] = sum(du.counters["graph_break"].values())
    except Exception as e:  # noqa: BLE001
        res["dynamo_counters"] = {"error": repr(e)[:200]}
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
    okw = {}
    if args.offload:
        okw = {"offload_layers": args.offload if args.offload == "auto" else int(args.offload), "gguf_packed": True}
    res["offload_kwargs"] = okw
    model, tok = FastLanguageModel.from_pretrained(str(work), gguf_file = os.path.basename(paths[0]),
                                                   max_seq_length = 64, **okw)
    res["load_s"] = round(time.time() - t, 1)
    def swaps():
        try:
            from unsloth_zoo import block_swap as BS
            lv = list(BS._LIVE_SWAPS)
            return {"live_swaps": len(lv), "swapped_blocks": sum(len(sw.blocks) for sw in lv),
                    "indices": [list(getattr(sw, "indices", []) or []) for sw in lv]}
        except Exception as e:  # noqa: BLE001
            return {"error": repr(e)[:300]}
    res["swap_after_load"] = swaps()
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
    res["swap_after_train"] = swaps()
    res["ok"] = bool(res["finite"]) and res["packed"]
    if args.gen_check:
        stage("gen_check")
        gc = {}
        try:
            FastLanguageModel.for_inference(model)
            prompt = ids[1:2, :12]
            outs = {}
            for uc in (False, True):
                with torch.no_grad():
                    g = model.generate(input_ids = prompt, attention_mask = torch.ones_like(prompt), max_new_tokens = 12,
                                       min_new_tokens = 12, do_sample = False, use_cache = uc)
                outs[uc] = g[0, prompt.shape[1]:].tolist()
            with torch.no_grad():
                full = torch.cat([prompt, torch.tensor([outs[False]], device = prompt.device)], 1)
                lg = model(input_ids = full, use_cache = False).logits[0, prompt.shape[1] - 1:-1].float()
                top2 = lg.topk(2, -1).values
                gc["min_top2_margin"] = float((top2[:, 0] - top2[:, 1]).min())
            gc["tokens_nocache"], gc["tokens_cache"] = outs[False], outs[True]
            gc["match"] = outs[False] == outs[True]
            gc["first_mismatch"] = next((i for i, (x, y) in enumerate(zip(outs[False], outs[True])) if x != y), None)
        except Exception as e:  # noqa: BLE001
            gc["error"] = f"{type(e).__name__}: {str(e)[:800]}"
            gc["traceback"] = traceback.format_exc()[-2500:]
        res["gen_check"] = gc
        res["swap_after_gen"] = swaps()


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


def cell_moecold():
    """AW7: cold-start MoE LoRA (fresh MoE autotune / Triton / Inductor / compile caches set by the probe env).
    tiny = the moe cell's tiny Qwen3-MoE; q30 = 2-layer full-width Qwen3-30B-A3B shape (128 experts, hidden 2048,
    moe_intermediate 768, top 8), random weights. Records first-step time, MoE backend, autotune log lines."""
    import logging
    import torch
    from transformers import AutoTokenizer, Qwen3MoeConfig, Qwen3MoeForCausalLM
    lines = []

    class H(logging.Handler):
        def emit(self, r):
            try:
                lines.append(r.getMessage()[:200])
            except Exception:  # noqa: BLE001
                pass

    for name in ("unsloth.kernels.moe", "unsloth.kernels.moe.autotune_cache", "unsloth_zoo"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        lg.addHandler(H())
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    versions()
    res["cache_env"] = {k: os.environ.get(k) for k in ("HOME", "USERPROFILE", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "UNSLOTH_COMPILE_LOCATION")}
    home = os.path.expanduser("~")
    acache = os.path.join(home, ".cache", "unsloth", "moe_autotune")
    res["autotune_cache_files_before"] = len(os.listdir(acache)) if os.path.isdir(acache) else 0
    stage("build")
    d = os.path.join(os.path.dirname(os.path.abspath(args.out)), "moe_" + args.shape)
    if not os.path.isfile(os.path.join(d, "config.json")):
        if args.shape == "q30":
            cfg = Qwen3MoeConfig(vocab_size = 151936, hidden_size = 2048, intermediate_size = 6144, moe_intermediate_size = 768,
                                 num_hidden_layers = 2, num_attention_heads = 32, num_key_value_heads = 4, head_dim = 128,
                                 num_experts = 128, num_experts_per_tok = 8, max_position_embeddings = 4096, norm_topk_prob = True,
                                 tie_word_embeddings = False, decoder_sparse_step = 1, mlp_only_layers = [])
        else:
            cfg = Qwen3MoeConfig(vocab_size = 151936, hidden_size = 256, intermediate_size = 512, moe_intermediate_size = 128,
                                 num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64,
                                 num_experts = 64, num_experts_per_tok = 4, max_position_embeddings = 2048,
                                 tie_word_embeddings = True, decoder_sparse_step = 1, mlp_only_layers = [])
        torch.manual_seed(0)
        m0 = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
        m0.save_pretrained(d)
        AutoTokenizer.from_pretrained(args.model).save_pretrained(d)
        del m0
    stage("load")
    t0 = time.time()
    model, tok = FastLanguageModel.from_pretrained(d, max_seq_length = 512, dtype = torch.bfloat16, load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 32, lora_dropout = 0.0, bias = "none",
                                             target_modules = TARGETS, use_gradient_checkpointing = "unsloth",
                                             random_state = 3407)
    res["load_s"] = round(time.time() - t0, 2)
    res["expert_lora"] = sum(1 for n, q in model.named_parameters() if q.requires_grad and "experts" in n)
    try:
        from unsloth_zoo.temporary_patches import moe_utils as mu
        res["moe_backend"] = mu.select_moe_backend()
    except Exception as e:  # noqa: BLE001
        res["moe_backend"] = "error: " + repr(e)[:200]
    train_sft(model, tok, "adamw_torch", args.steps, 1e-3)
    res["first_step_s"] = res["step_s"][0] if res.get("step_s") else None
    res["autotune_cache_files_after"] = len(os.listdir(acache)) if os.path.isdir(acache) else 0
    res["autotune_log"] = {"running": sum("Running MoE kernel auto-tuning" in x for x in lines),
                           "pretuned": sum("retuned" in x for x in lines),
                           "fwd": sum("Autotuning forward kernel" in x for x in lines),
                           "dx": sum("Autotuning backward dX" in x for x in lines),
                           "dw": sum("Autotuning backward dW" in x for x in lines),
                           "cached": sum("cached" in x.lower() for x in lines)}
    res["autotune_lines"] = lines[:40]
    res["ok"] = bool(res["finite"])


try:
    {"moecold": cell_moecold, "srfull": cell_srfull, "srdiag": cell_srdiag, "sft16": cell_sft16, "qlora": cell_sft16, "dora": cell_sft16, "moe": cell_moe, "q4x": cell_q4x, "full": cell_full, "gen4": cell_gen4}[args.cell]()
    res["stage"] = "done"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
sys.stdout.flush()
os._exit(0)
