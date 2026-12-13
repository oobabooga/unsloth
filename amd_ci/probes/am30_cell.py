#!/usr/bin/env python3
"""One AM30 cell (observes only, JSON to --out). Merged GPU-path PRs on ROCm, base vs head.

Items:
  clip     unsloth #23326: SFT LoRA r16 Qwen3-0.6B bf16, optim adamw_8bit, max_grad_norm 1.0 (Trainer clip then the
           shim's multi-tensor step). Records the deferred-clip counters (head only), the defer gate, LoRA weight
           sha after training, losses, grad norms, step times, peak memory. Also the timing cell for step time.
  int8     unsloth #23382: same SFT with UNSLOTH_LORA_BASE_INT8=1 (driver env); int8 support reason for the device,
           INT8_LORA_STATS (fwd, fwd_fused_lora), int8 state count, losses, LoRA weight sha.
  decode_a unsloth #23392: Qwen3-0.6B for_inference greedy generate (bsz 2, 48 new tokens) + GRPO 4 steps (no vLLM)
           with the generic decode graph stats, decode-graph enabled flags, token sha, GRPO losses.
  decode_b unsloth #23392: tiny random Qwen4 MoE (hybrid linear + compressed attention caches, the PR's test config),
           bf16 on the GPU: static-cache greedy generate eager vs _GraphDecodeSteps, default and with
           _decode_graphs.ENABLED forced True; tokens sha, GG.stats.
  inkling  unsloth #23349: tiny random Inkling 2 (loop and plain, the PR's test config) fp32 on the GPU:
           enable_inkling2_flex in auto mode (ROCm should keep eager) and forced (UNSLOTH_INKLING2_FLEX=1):
           logits sha, flex vs eager relative error, gradients finite, flex stats.
"""
from __future__ import annotations

import argparse, contextlib, hashlib, io, json, math, os, random, statistics, sys, time, traceback
from pathlib import Path

WORDS = ("the of and to in is was for on as with by he at from his an were are which this be or has had not but "
         "first one their its new after who they have two also been other more all she time year can city state "
         "river music school family war world house water light number system people group under began").split()

ap = argparse.ArgumentParser()
ap.add_argument("--item", required = True)
ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
ap.add_argument("--steps", type = int, default = 20)
ap.add_argument("--work", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"stage": "start", "item": a.item, "model": a.model,
             "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


def sha_tensors(named):
    h = hashlib.sha256()
    for n, t in named:
        h.update(n.encode())
        h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


log = io.StringIO()
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
try:
    import unsloth  # noqa: F401
    import torch, transformers, unsloth_zoo

    res["unsloth_file"] = unsloth.__file__
    v = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
         "unsloth_zoo": unsloth_zoo.__version__}
    try:
        import trl, peft
        v.update(trl = trl.__version__, peft = peft.__version__)
    except Exception as e:  # noqa: BLE001
        v["trl_err"] = repr(e)[:200]
    v["device"] = torch.cuda.get_device_name(0)
    v["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    v["capability"] = list(torch.cuda.get_device_capability(0))
    res["versions"] = v
    res["stage"] = "imported"
    dump()
    engage: dict = {}
    times, marks = {}, {}

    def make_timer():
        from transformers import TrainerCallback

        class Timer(TrainerCallback):
            def on_step_begin(self, args, state, control, **kw):
                torch.cuda.synchronize()
                marks["t"] = time.perf_counter()

            def on_step_end(self, args, state, control, **kw):
                torch.cuda.synchronize()
                if "t" in marks:
                    times[int(state.global_step)] = time.perf_counter() - marks.pop("t")
        return Timer()

    def load():
        from unsloth import FastLanguageModel
        m, t = FastLanguageModel.from_pretrained(a.model, max_seq_length = 1024, load_in_4bit = False,
                                                 dtype = torch.bfloat16)
        m = FastLanguageModel.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
                                             random_state = 3407, target_modules = TARGETS,
                                             use_gradient_checkpointing = "unsloth")
        return m, t

    def lora_named(m):
        return sorted((n, p) for n, p in m.named_parameters() if p.requires_grad and ".lora_" in n)

    def sft(model, tok, optim):
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
        rng = random.Random(0)
        ds = Dataset.from_dict({"text": [" ".join(rng.choice(WORDS) for _ in range(rng.choice([200, 240, 280]))) + "."
                                         for _ in range(64)]})
        cfg = SFTConfig(output_dir = str(a.work / "out"), max_steps = a.steps, per_device_train_batch_size = 2,
                        gradient_accumulation_steps = 2, learning_rate = 2e-4, logging_steps = 1, seed = 3407,
                        report_to = "none", max_length = 512, dataset_text_field = "text", optim = optim,
                        lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True, save_strategy = "no",
                        dataloader_num_workers = 0, packing = False, max_grad_norm = 1.0)
        tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [make_timer()])
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(log):
            tr.train()
        res["losses"] = {int(h["step"]): float(h["loss"]) for h in tr.state.log_history if "loss" in h}
        res["grad_norms"] = {int(h["step"]): float(h["grad_norm"]) for h in tr.state.log_history if "grad_norm" in h}
        res["lora_sha"] = sha_tensors(lora_named(model))
        return tr

    if a.item == "clip":
        model, tok = load()
        import bitsandbytes as bnb
        try:
            import bitsandbytes.optim.optimizer as bo
        except Exception:  # noqa: BLE001
            bo = None
        tr = sft(model, tok, "adamw_8bit")
        opt = getattr(tr.optimizer, "optimizer", tr.optimizer)
        engage.update(optimizer = f"{type(opt).__module__}.{type(opt).__name__}", bnb_file = bnb.__file__,
                      defer_gate_present = hasattr(bo, "_defer_clip_wanted") if bo else None,
                      defer_wanted = bo._defer_clip_wanted() if bo is not None and hasattr(bo, "_defer_clip_wanted") else None,
                      clip_deferred = (getattr(bo, "CLIP_DEFERRED", None) or [None])[0] if bo else None,
                      clip_folded = (getattr(bo, "CLIP_FOLDED", None) or [None])[0] if bo else None,
                      clip_patched = getattr(bo, "_CLIP_PATCHED", None) if bo else None,
                      clip_fn = getattr(torch.nn.utils.clip_grad_norm_, "__module__", None),
                      multi_tensor_steps = len(getattr(opt, "_unsloth_multi_tensor_steps", {}) or {}) if hasattr(opt, "_unsloth_multi_tensor_steps") else None)
        try:
            import unsloth.kernels.adam8bit_blockwise as ab
            engage.update(launchers = len(getattr(ab, "_LAUNCHERS", {})),
                          planned_launches = ab.PLANNED_LAUNCHES[0] if hasattr(ab, "PLANNED_LAUNCHES") else None)
        except Exception as e:  # noqa: BLE001
            engage["ab_err"] = repr(e)[:200]
    elif a.item == "int8":
        import unsloth.kernels.int8_lora as i8
        engage["supported_reason"] = i8.int8_lora_supported(torch.device("cuda", 0))
        engage["has_fused_lora"] = hasattr(i8, "int8_lora_mm_lora")
        i8.reset_int8_lora_stats()
        model, tok = load()
        sft(model, tok, "adamw_torch")
        st = {}
        for m in model.modules():
            for k in ("_unsloth_fp8_lora_state", "_unsloth_int8_lora_state", "_unsloth_lowp_state"):
                x = m.__dict__.get(k)
                if x is not None:
                    st[type(x).__name__] = st.get(type(x).__name__, 0) + 1
        cls = {}
        for m in model.modules():
            n = type(m).__name__
            if "int8" in n.lower() or "fp8" in n.lower() or "Int8" in n:
                cls[n] = cls.get(n, 0) + 1
        engage.update(stats = dict(i8.INT8_LORA_STATS), states = st, classes = cls,
                      recipe = str(getattr(model.config, "unsloth_fp8_lora", None) or getattr(model, "_unsloth_fp8_lora", None)))
    elif a.item == "decode_a":
        from unsloth import FastLanguageModel
        import unsloth.models._decode_graphs as G
        GG = None
        try:
            import unsloth.models._generic_decode_graphs as GG
        except Exception as e:  # noqa: BLE001
            engage["gg_err"] = repr(e)[:200]
        model, tok = load()
        engage["G_enabled"] = bool(G.enabled())
        if GG is not None:
            engage["GG_backend_available"] = bool(GG._BACKEND.available()) if hasattr(GG, "_BACKEND") else None
        FastLanguageModel.for_inference(model)
        tok.padding_side = "left"
        enc = tok(["The history of the river city began when", "In the first year the school"], return_tensors = "pt",
                  padding = True).to("cuda")
        outs = []
        for rep in range(2):
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens = 48, min_new_tokens = 48, do_sample = False, use_cache = True)
            outs.append(out.cpu())
        res["tokens_sha"] = [hashlib.sha256(o.numpy().tobytes()).hexdigest() for o in outs]
        res["tokens_tail"] = outs[0][:, -12:].tolist()
        engage["gg_stats_infer"] = GG.stats(model) if GG is not None else None
        engage["infer_graph_attr"] = sorted(k for k in model.__dict__ if "graph" in k.lower())
        FastLanguageModel.for_training(model)
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        rng = random.Random(0)
        ps = [" ".join(rng.choice(WORDS) for _ in range(rng.randint(40, 120))) + ". Continue the story:" for _ in range(32)]

        def reward(completions, **kw):
            return [-abs(len(c if isinstance(c, str) else str(c)) - 60) / 60.0 for c in completions]
        cfg = GRPOConfig(output_dir = str(a.work / "out"), per_device_train_batch_size = 4, num_generations = 4,
                         gradient_accumulation_steps = 1, max_completion_length = 24, max_steps = 4, beta = 0.0,
                         learning_rate = 5e-5, logging_steps = 1, seed = 3407, report_to = "none", bf16 = True,
                         save_strategy = "no", temperature = 1.0)
        tr = GRPOTrainer(model = model, processing_class = tok, reward_funcs = reward,
                         train_dataset = Dataset.from_dict({"prompt": ps}), args = cfg, callbacks = [make_timer()])
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(log):
            tr.train()
        res["losses"] = {int(h["step"]): float(h["loss"]) for h in tr.state.log_history if "loss" in h}
        res["rewards"] = {int(h["step"]): float(h.get("reward", float("nan"))) for h in tr.state.log_history if "reward" in h}
        unwrapped = tr.accelerator.unwrap_model(tr.model)
        engage["gg_stats_grpo"] = GG.stats(unwrapped) if GG is not None else None
        try:
            engage["gg_stats_grpo_base"] = GG.stats(unwrapped.base_model.model) if GG is not None else None
        except Exception:  # noqa: BLE001
            pass
    elif a.item == "decode_b":
        import unsloth.models._decode_graphs as G
        import unsloth.models._generic_decode_graphs as GG
        from unsloth.models import vision
        from transformers import Qwen4MoeForCausalLM
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        torch.manual_seed(0)
        config = Qwen4MoeTextConfig(
            vocab_size = 1000, hidden_size = 64, num_hidden_layers = 4,
            layer_types = ["linear_attention"] * 3 + ["full_attention"], num_attention_heads = 4,
            num_key_value_heads = 1, head_dim = 16, linear_num_key_heads = 2, linear_num_value_heads = 4,
            linear_key_head_dim = 16, linear_value_head_dim = 16, linear_conv_kernel_dim = 4, num_experts = 4,
            num_experts_per_tok = 2, moe_intermediate_size = 32, shared_expert_intermediate_size = 32, hc_lowrank = 8,
            ple_embed_dim = 64, ple_layer_ids = [2], ngram_vocab_size_base = 2000, split_ngram_parts = 8,
            make_ngram_vocab_size_divisible_by = 8, indexer_n_heads = 2, indexer_head_dim = 16, indexer_budget = 4,
            indexer_compress_ratio = 4, max_position_embeddings = 1024, mtp_num_hidden_layers = 0, eos_token_id = 2,
            bos_token_id = 1)
        model = Qwen4MoeForCausalLM(config).float().eval().to(torch.bfloat16).cuda()
        g = torch.Generator().manual_seed(1)
        ids = torch.randint(3, 1000, (2, 9), generator = g)
        mask = torch.ones_like(ids)
        mask[0, :3] = 0
        ids[0, :3] = 0
        ids, mask = ids.cuda(), mask.cuda()

        def gen(graphs, new = 48):
            scope = vision._GraphDecodeSteps(model) if graphs else contextlib.nullcontext()
            with torch.inference_mode(), scope:
                return model.generate(input_ids = ids, attention_mask = mask, max_new_tokens = new,
                                      min_new_tokens = new, do_sample = False, cache_implementation = "static",
                                      pad_token_id = 0, disable_compile = True).cpu()

        engage["G_enabled_default"] = bool(G.enabled())
        engage["GG_backend_available"] = bool(GG._BACKEND.available()) if hasattr(GG, "_BACKEND") else None
        out = {}
        for tag, force in (("default", None), ("forced", True)):
            G.ENABLED = force
            model.__dict__.pop(GG._ATTR, None)
            e = gen(False)
            model.__dict__.pop(GG._ATTR, None)
            gr = gen(True)
            out[tag] = {"eager_sha": hashlib.sha256(e.numpy().tobytes()).hexdigest(),
                        "graph_sha": hashlib.sha256(gr.numpy().tobytes()).hexdigest(),
                        "equal": bool(torch.equal(e, gr)), "stats": GG.stats(model), "tail": gr[:, -8:].tolist()}
            res[f"tokens_{tag}"] = out[tag]
            dump()
        G.ENABLED = None
        engage.update({f"stats_{k}": v_["stats"] for k, v_ in out.items()})
        res["losses"] = {}
    elif a.item == "inkling":
        import unsloth.models.inkling2_flex as fx
        from transformers import AutoModelForImageTextToText
        from transformers.models.inkling2.configuration_inkling2 import Inkling2Config
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig

        def tiny(loop):
            text = dict(vocab_size = 256, unpadded_vocab_size = 250, hidden_size = 32, num_hidden_layers = 12,
                        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, swa_num_attention_heads = 4,
                        swa_num_key_value_heads = 2, swa_head_dim = 8, d_rel = 4, rel_extent = 12,
                        sliding_window_size = 6, n_routed_experts = 4, num_experts_per_tok = 2,
                        moe_intermediate_size = 16, attention_dropout = 0.0)
            vision_cfg = dict(model_type = "inkling2_vision", hidden_size = 16, num_hidden_layers = 1,
                              num_attention_heads = 2, projection_hidden_dim = 32, text_hidden_size = 32)
            if loop:
                text.update(loop_layer_index_start = 6, loop_layer_index_end = 12, loop_num_passes = 2, loop_gate_rank = 4)
                config = Inkling2LoopConfig(text_config = text, vision_config = vision_cfg)
            else:
                config = Inkling2Config(text_config = text, vision_config = vision_cfg)
            torch.manual_seed(0)
            m = AutoModelForImageTextToText.from_config(config, dtype = torch.float32, experts_implementation = "eager")
            gen_ = torch.Generator().manual_seed(0)
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if p.is_floating_point():
                        noise = torch.randn(p.shape, generator = gen_, dtype = torch.float32)
                        p.copy_(noise * (0.5 if p.ndim == 1 else 0.2) + (1.0 if p.ndim == 1 and "norm" in name else 0.0))
            return m.cuda().train()

        def fb(m, L = 30):
            gen_ = torch.Generator().manual_seed(L)
            ids = torch.randint(3, 250, (2, L), generator = gen_).cuda()
            mask = torch.ones_like(ids)
            mask[0, :3] = 0
            m.zero_grad(set_to_none = True)
            logits = m(input_ids = ids, attention_mask = mask, use_cache = False).logits
            valid = mask.bool()
            loss = (logits.logsumexp(-1) * valid).sum() / valid.sum()
            loss.backward()
            grads = [(n, p.grad) for n, p in m.named_parameters() if p.grad is not None and "vision" not in n]
            return logits.detach()[valid].float(), float(loss), grads

        def rel(x, y):
            d = float((x.double() - y.double()).norm())
            return 0.0 if d == 0 else d / max(float(y.double().norm()), 1e-300)

        engage["available"] = bool(fx.available())
        out = {}
        for loop in (True, False):
            for mode in ("auto", "1"):
                tag = f"{'loop' if loop else 'plain'}_{mode}"
                os.environ[fx.ENV] = mode
                fx._FAILED.clear() if hasattr(fx, "_FAILED") and hasattr(fx._FAILED, "clear") else None
                m = tiny(loop)
                r = {}
                try:
                    r["enabled"] = bool(fx.enable_inkling2_flex(m, verbose = False))
                except Exception as e:  # noqa: BLE001
                    r["enabled"] = None
                    r["enable_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                r["failed"] = {k: str(v_)[:200] for k, v_ in dict(getattr(fx, "_FAILED", {}) or {}).items()}
                tc = m.config.text_config
                r["attn_impl"] = getattr(tc, "_attn_implementation", None)
                try:
                    fx.reset_stats()
                    lg, loss, grads = fb(m)
                    r["stats"] = fx.stats()
                    r["logits_sha"] = hashlib.sha256(lg.cpu().numpy().tobytes()).hexdigest()
                    r["loss"] = loss
                    r["grads_finite"] = all(bool(torch.isfinite(gg).all()) for _, gg in grads)
                    r["grads_sha"] = sha_tensors(grads)
                    if r["enabled"]:
                        tc._attn_implementation = "eager"
                        lg2, loss2, grads2 = fb(m)
                        tc._attn_implementation = fx.ATTN_KEY
                        r["rel_vs_eager_logits"] = rel(lg, lg2)
                        g2 = dict(grads2)
                        errs = sorted(rel(gg, g2[n]) for n, gg in grads if n in g2 and torch.isfinite(g2[n]).all())
                        r["rel_vs_eager_grad_max"] = errs[-1] if errs else None
                        r["rel_vs_eager_grad_med"] = errs[len(errs) // 2] if errs else None
                    r["ok"] = math.isfinite(loss)
                except Exception as e:  # noqa: BLE001
                    r["ok"] = False
                    r["error"] = f"{type(e).__name__}: {str(e)[:600]}"
                    r["traceback"] = traceback.format_exc()[-1500:]
                out[tag] = r
                res["inkling"] = out
                dump()
                del m
                torch.cuda.empty_cache()
        os.environ.pop(fx.ENV, None)
        engage.update({k: (r.get("enabled"), r.get("stats"), r.get("ok")) for k, r in out.items()})
        res["losses"] = {}
    else:
        raise SystemExit(f"unknown item {a.item}")
    torch.cuda.synchronize()
    res.setdefault("peak_alloc_mib", torch.cuda.max_memory_allocated() / 2**20)
    res.setdefault("peak_reserved_mib", torch.cuda.max_memory_reserved() / 2**20)
    res["finite_losses"] = all(math.isfinite(x) for x in (res.get("losses") or {}).values())
    res["step_s"] = times
    timed = [times[s] for s in sorted(times) if s > 2]
    res["step_s_med"] = statistics.median(timed) if timed else None
    res["engage"] = engage
    res["stage"] = "done"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-4000:]
    res["engage_partial"] = locals().get("engage")
res["log_tail"] = log.getvalue()[-1500:]
dump()
