#!/usr/bin/env python3
"""One AM29 training cell (item adam: SFT LoRA, optim adamw_8bit, unsloth #23333; others from AM28) (observes only, JSON to --out). Qwen3 --model, bf16, LoRA r16 on all linears.

Items:
  pg      GRPO, beta 0.04, 4 rows x steps_per_generation 2, prompts of varied length, PrefixGrouper forced
          past its size thresholds (MIN_SAVED 0, TOKR 1.0): micro-batch ref scoring through PrefixGrouper (#20391)
  resume  GRPO 2 epochs over 4 prompts (1 prompt per step), checkpoint at the epoch end, then a fresh model
          resumed from it: prompt order of the resumed epoch vs the uninterrupted run (#23265)
  rloo    RLOOTrainer with eval every 2 steps: model.training seen by the reward during eval rollouts (#23275)
  bf16    SFT with get_peft_model(lora_dtype=bf16), checkpoint at step 4, Trainer resume on the same model:
          adapter identity / dtype after resume (#23281)
  gguf    gguf_packed Q4_K_M + LoRA, SFT; UNSLOTH_GGUF_LORA_INT8 / UNSLOTH_INT8_LORA_CACHE_T set by the driver:
          int8 state count and the dgrad wqt argument (#23266)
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
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--work", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
res: dict = {"stage": "start", "item": a.item, "model": a.model,
             "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}


def dump():
    a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")


if a.item == "pg":
    # The 0.6B prompts here save ~450 tokens per group; the default 1024 floor would route them to the packed path.
    os.environ.setdefault("UNSLOTH_GRPO_PREFIX_GROUPER_MIN_SAVED", "0")
log = io.StringIO()
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch, transformers, trl, peft, unsloth_zoo
    from datasets import Dataset
    from transformers import TrainerCallback

    res["unsloth_file"] = unsloth.__file__
    res["zoo_file"] = unsloth_zoo.__file__
    v = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
         "trl": trl.__version__, "peft": peft.__version__, "unsloth_zoo": unsloth_zoo.__version__}
    v["device"] = torch.cuda.get_device_name(0)
    v["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    v["capability"] = list(torch.cuda.get_device_capability(0))
    res["versions"] = v
    res["stage"] = "imported"
    dump()
    dev = torch.device("cuda")
    engage: dict = {}
    times, marks = {}, {}

    class Timer(TrainerCallback):
        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            marks["t"] = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            if "t" in marks:
                times[int(state.global_step)] = time.perf_counter() - marks.pop("t")

    def load(lora_dtype = None):
        if a.item == "gguf":
            repo = a.model + "-GGUF"
            fname = a.model.split("/")[-1] + "-Q4_K_M.gguf"
            m, t = FastLanguageModel.from_pretrained(repo, gguf_file = fname, gguf_packed = True, max_seq_length = 1024,
                                                     dtype = torch.bfloat16)
        else:
            m, t = FastLanguageModel.from_pretrained(a.model, max_seq_length = 1024, load_in_4bit = False,
                                                     dtype = torch.bfloat16)
        pk = dict(r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407,
                  target_modules = TARGETS, use_gradient_checkpointing = "unsloth")
        if lora_dtype is not None:
            pk["lora_dtype"] = lora_dtype
        m = FastLanguageModel.get_peft_model(m, **pk)
        return m, t

    def finish(trainer, key = "losses"):
        res[key] = {int(h["step"]): float(h["loss"]) for h in trainer.state.log_history if "loss" in h}

    def prompts(n, seed, lo, hi):
        rng = random.Random(seed)
        return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi))) + ". Continue the story:" for _ in range(n)]

    seen = []

    def reward(completions, prompts = None, **kw):
        seen.append(list(prompts or []))
        out = []
        for c in completions:
            s = c if isinstance(c, str) else str(c)
            out.append(-abs(len(s) - 60) / 60.0)
        return out

    t0 = time.perf_counter()
    if a.item == "pg":
        model, tok = load()
        res["load_s"] = time.perf_counter() - t0
        from trl import GRPOConfig, GRPOTrainer
        ds = Dataset.from_dict({"prompt": prompts(64, 0, 60, 220)})
        cfg = GRPOConfig(output_dir = str(a.work / "out"), per_device_train_batch_size = 4, num_generations = 4,
                         steps_per_generation = 2, gradient_accumulation_steps = 2, max_completion_length = 24,
                         max_steps = a.steps, beta = 0.04, learning_rate = 5e-5, logging_steps = 1, seed = 3407,
                         report_to = "none", bf16 = True, save_strategy = "no", temperature = 1.0)
        trainer = GRPOTrainer(model = model, processing_class = tok, reward_funcs = reward, train_dataset = ds,
                              args = cfg, callbacks = [Timer()])
        module = sys.modules[type(trainer).__module__]
        widths, windows = [], []
        engage["pg_fn_present"] = getattr(module, "_pg_enabled_fn", None) is not None
        build = getattr(module, "_pg_build_layout", None)
        if build is not None:
            def counting_build(*ba, **bk):
                layout = build(*ba, **bk)
                if layout is not None and not getattr(type(layout), "_am28_counted", False):
                    extract = type(layout).extract_logps

                    def counting_extract(self, *ea, **ek):
                        out = extract(self, *ea, **ek)
                        widths.append(int(out.shape[1]))
                        return out
                    type(layout).extract_logps = counting_extract
                    type(layout)._am28_counted = True
                return layout
            module._pg_build_layout = counting_build
        score = getattr(module, "_unsloth_grpo_score_micro_batches", None)
        if score is not None:
            def counting_score(tr, *sa, **sk):
                windows.append(1)
                return score(tr, *sa, **sk)
            module._unsloth_grpo_score_micro_batches = counting_score
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(log):
            trainer.train()
        finish(trainer)
        unwrapped = trainer.accelerator.unwrap_model(trainer.model)
        engage.update(pg_extract_calls = len(widths), pg_widths = widths[:40],
                      micro_batch_scored = getattr(trainer, "_unsloth_grpo_micro_batch_scored", None),
                      score_calls = len(windows),
                      pg_nograd_disabled = bool(getattr(unwrapped, "_unsloth_prefix_grouper_nograd_disabled", False)))
    elif a.item == "resume":
        from trl import GRPOConfig, GRPOTrainer
        ps = prompts(4, 1, 40, 120)
        ds = Dataset.from_dict({"prompt": ps})

        def run(resume_from = None):
            m, t = load()
            seen.clear()
            cfg = GRPOConfig(output_dir = str(a.work / "out"), per_device_train_batch_size = 4, num_generations = 4,
                             steps_per_generation = 1, gradient_accumulation_steps = 1, max_completion_length = 24,
                             num_train_epochs = 2, learning_rate = 5e-5, logging_steps = 1, seed = 3407,
                             report_to = "none", bf16 = True, save_strategy = "steps", save_steps = 4,
                             temperature = 1.0)
            tr = GRPOTrainer(model = m, processing_class = t, reward_funcs = reward, train_dataset = ds, args = cfg,
                             callbacks = [Timer()] if resume_from is None else [])
            sampler = tr._get_train_sampler() if hasattr(tr, "_get_train_sampler") else None
            engage.setdefault("sampler", type(sampler).__name__ if sampler is not None else None)
            engage.setdefault("sampler_has_set_epoch", hasattr(sampler, "set_epoch"))
            if resume_from is None:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            with contextlib.redirect_stdout(log):
                tr.train(resume_from_checkpoint = resume_from)
            order = [ps.index(p[0]) if p and p[0] in ps else -1 for p in seen]
            return tr, order

        trainer, full_order = run()
        finish(trainer)
        res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
        res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        ck = a.work / "out" / "checkpoint-4"
        del trainer
        torch.cuda.empty_cache()
        res["stage"] = "resuming"
        dump()
        tr2, resumed_order = run(str(ck))
        res["resumed_losses"] = {int(h["step"]): float(h["loss"]) for h in tr2.state.log_history if "loss" in h}
        engage.update(full_order = full_order, resumed_order = resumed_order, checkpoint = ck.is_dir(),
                      resumed_matches_full_epoch2 = resumed_order == full_order[4:8],
                      resumed_replays_epoch1 = resumed_order == full_order[0:4] and full_order[0:4] != full_order[4:8])
    elif a.item == "rloo":
        model, tok = load()
        res["load_s"] = time.perf_counter() - t0
        from trl import RLOOConfig, RLOOTrainer
        import inspect
        fields = set(inspect.signature(RLOOConfig.__init__).parameters)
        engage["rloo_has_num_generations"] = "num_generations" in fields
        phase = {"eval": False}
        modes = []

        def rreward(completions, **kw):
            modes.append([phase["eval"], bool(trainer.model.training)])
            return reward(completions, **kw)

        want = dict(output_dir = str(a.work / "out"), per_device_train_batch_size = 4, num_generations = 4,
                    per_device_eval_batch_size = 4, max_completion_length = 24, max_steps = a.steps,
                    learning_rate = 5e-5, logging_steps = 1, seed = 3407, report_to = "none", bf16 = True,
                    save_strategy = "no", eval_strategy = "steps", eval_steps = 2, temperature = 1.0)
        cfg = RLOOConfig(**{k: x for k, x in want.items() if k in fields})
        trainer = RLOOTrainer(model = model, processing_class = tok, reward_funcs = rreward,
                              train_dataset = Dataset.from_dict({"prompt": prompts(64, 2, 40, 120)}),
                              eval_dataset = Dataset.from_dict({"prompt": prompts(4, 3, 40, 120)}),
                              args = cfg, callbacks = [Timer()])
        evaluate = trainer.evaluate

        def evaluate_marked(*ea, **ek):
            phase["eval"] = True
            try:
                return evaluate(*ea, **ek)
            finally:
                phase["eval"] = False
        trainer.evaluate = evaluate_marked
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(log):
            trainer.train()
        finish(trainer)
        res["eval_losses"] = {int(h["step"]): float(h["eval_loss"]) for h in trainer.state.log_history if "eval_loss" in h}
        ev = [m for m in modes if m[0]]
        engage.update(eval_scorings = len(ev), eval_scored_in_train_mode = sum(1 for m in ev if m[1]),
                      train_scorings = sum(1 for m in modes if not m[0]),
                      train_scored_in_eval_mode = sum(1 for m in modes if not m[0] and not m[1]))
    elif a.item == "bf16":
        from trl import SFTConfig, SFTTrainer
        rng = random.Random(0)
        ds = Dataset.from_dict({"text": [" ".join(rng.choice(WORDS) for _ in range(rng.choice([200, 240, 280]))) + "."
                                         for _ in range(64)]})

        def run(model, tok, resume_from = None, cbs = ()):
            cfg = SFTConfig(output_dir = str(a.work / "out"), max_steps = a.steps, per_device_train_batch_size = 2,
                            gradient_accumulation_steps = 2, learning_rate = 2e-4, logging_steps = 1, seed = 3407,
                            report_to = "none", max_length = 512, dataset_text_field = "text", optim = "adamw_torch",
                            lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True, save_strategy = "steps",
                            save_steps = 4, dataloader_num_workers = 0, packing = False)
            tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = list(cbs))
            with contextlib.redirect_stdout(log):
                tr.train(resume_from_checkpoint = resume_from)
            return tr

        model, tok = load(lora_dtype = torch.bfloat16)
        res["load_s"] = time.perf_counter() - t0
        lora = lambda m: {n: p for n, p in m.named_parameters() if p.requires_grad and ".lora_" in n}
        engage["lora_dtypes_before"] = sorted({str(p.dtype) for p in lora(model).values()})
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        trainer = run(model, tok, cbs = [Timer()])
        finish(trainer)
        res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
        res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        del trainer
        res["stage"] = "resuming"
        dump()
        model2, tok2 = load(lora_dtype = torch.bfloat16)
        before = {n: id(p) for n, p in lora(model2).items()}
        tr2 = run(model2, tok2, resume_from = str(a.work / "out" / "checkpoint-4"))
        after = lora(model2)
        opt_ids = {id(p) for g in tr2.optimizer.param_groups for p in g["params"]}
        engage.update(lora_params = len(before), same_objects = sum(1 for n, i in before.items() if n in after and id(after[n]) == i),
                      lora_dtypes_after = sorted({str(p.dtype) for p in after.values()}),
                      live_adapters_in_optimizer = sum(1 for p in after.values() if id(p) in opt_ids))
        res["resumed_losses"] = {int(h["step"]): float(h["loss"]) for h in tr2.state.log_history if "loss" in h}
    elif a.item == "gguf":
        import unsloth.kernels.int8_lora as i8
        calls = {"dgrad": 0, "wqt_given": 0}
        real = getattr(i8, "int8_lora_dgrad", None)
        if real is not None:
            import inspect
            names = list(inspect.signature(real).parameters)

            def dgrad(*da, **dk):
                calls["dgrad"] += 1
                w = dk.get("wqt", da[names.index("wqt")] if "wqt" in names and names.index("wqt") < len(da) else None)
                calls["wqt_given"] += int(w is not None)
                return real(*da, **dk)
            i8.int8_lora_dgrad = dgrad
        engage["cache_t_flag"] = getattr(i8, "_CACHE_T", None)
        model, tok = load()
        res["load_s"] = time.perf_counter() - t0
        from trl import SFTConfig, SFTTrainer
        rng = random.Random(0)
        ds = Dataset.from_dict({"text": [" ".join(rng.choice(WORDS) for _ in range(rng.choice([200, 240, 280]))) + "."
                                         for _ in range(64)]})
        cfg = SFTConfig(output_dir = str(a.work / "out"), max_steps = a.steps, per_device_train_batch_size = 2,
                        gradient_accumulation_steps = 2, learning_rate = 2e-4, logging_steps = 1, seed = 3407,
                        report_to = "none", max_length = 512, dataset_text_field = "text", optim = "adamw_torch",
                        lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True, save_strategy = "no",
                        dataloader_num_workers = 0, packing = False)
        trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [Timer()])
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(log):
            trainer.train()
        finish(trainer)
        st = {}
        for m in model.modules():
            x = m.__dict__.get("_unsloth_packed_state")
            if x is not None:
                st[type(x).__name__] = st.get(type(x).__name__, 0) + 1
        engage.update(calls, gguf_states = st)
    elif a.item == "adam":
        model, tok = load()
        res["load_s"] = time.perf_counter() - t0
        from trl import SFTConfig, SFTTrainer
        rng = random.Random(0)
        ds = Dataset.from_dict({"text": [" ".join(rng.choice(WORDS) for _ in range(rng.choice([200, 240, 280]))) + "."
                                         for _ in range(64)]})
        cfg = SFTConfig(output_dir = str(a.work / "out"), max_steps = a.steps, per_device_train_batch_size = 2,
                        gradient_accumulation_steps = 2, learning_rate = 2e-4, logging_steps = 1, seed = 3407,
                        report_to = "none", max_length = 512, dataset_text_field = "text", optim = "adamw_8bit",
                        lr_scheduler_type = "linear", warmup_steps = 0, bf16 = True, save_strategy = "no",
                        dataloader_num_workers = 0, packing = False)
        trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [Timer()])
        res["stage"] = "training"
        dump()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(log):
            trainer.train()
        finish(trainer)
        import unsloth.kernels.adam8bit_blockwise as ab
        import bitsandbytes as bnb
        opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
        L = getattr(ab, "_LAUNCHERS", {})
        engage.update(optimizer = f"{type(opt).__module__}.{type(opt).__name__}", bnb_file = bnb.__file__,
                      ab_file = ab.__file__, launchers = len(L), key_lens = sorted({len(k) for k in L}),
                      planned_launches = ab.PLANNED_LAUNCHES[0] if hasattr(ab, "PLANNED_LAUNCHES") else None,
                      hip_flag = getattr(ab, "_HIP", "absent"),
                      n_params = sum(1 for g in opt.param_groups for p in g["params"]))
    else:
        raise SystemExit(f"unknown item {a.item}")
    torch.cuda.synchronize()
    res.setdefault("peak_alloc_mib", torch.cuda.max_memory_allocated() / 2**20)
    res.setdefault("peak_reserved_mib", torch.cuda.max_memory_reserved() / 2**20)
    res["finite_losses"] = bool(res.get("losses")) and all(math.isfinite(x) for x in res["losses"].values())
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
