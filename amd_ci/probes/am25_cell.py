#!/usr/bin/env python3
"""One cold training run (fresh Inductor / Triton / Unsloth compile + mega caches, fresh process) at the zoo state on
PYTHONPATH. Observes only; writes JSON via --out.

Cases:
  full  unsloth/Qwen3-0.6B full finetune, bf16, bs 2 x seq 1024, torch AdamW lr 1e-5
  moe   random-weight Qwen3-MoE with Qwen3-30B-A3B expert sizes (hidden 2048, 128 experts x 768, top-8, 2 layers),
        16-bit LoRA r=16 on attention + experts (target_parameters), bs 2 x seq 512, AdamW lr 1e-4

Records per-step wall time (cuda-synchronised), losses, Dynamo counters (graphs, graph breaks, recompiles), the
combo-kernel scheduler activity (speedup_by_combo_kernel calls / results, combo kernels generated), the
benchmark_combo_kernel value get_torch_compile_options returns, and compile-error lines in its own stderr."""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--case", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 25)
ap.add_argument("--moe-dir", default = "")
args = ap.parse_args()
rec = {"case": args.case, "stage": "start"}


def dump():
    with open(args.out, "w", encoding = "utf-8") as f:
        json.dump(rec, f, indent = 1, default = str)


COMBO = {"speedup_calls": 0, "speedup_true": 0, "speedup_false": 0, "codegen_combo": 0, "combo_subkernels": 0}


def hook_combo():
    """Wrap (outermost, after the zoo's own wrapper) the scheduler's combo decision and the combo codegen."""
    import functools
    try:
        from torch._inductor.scheduler import Scheduler
        orig = Scheduler.speedup_by_combo_kernel

        @functools.wraps(orig)
        def counted(self, *a, **k):
            r = orig(self, *a, **k)
            COMBO["speedup_calls"] += 1
            COMBO["speedup_true" if r else "speedup_false"] += 1
            try:
                import torch._inductor.config as ic
                from torch._inductor.virtualized import V
                nodes = a[0] if a else k.get("nodes", ())
                desc = []
                for n in nodes:
                    red = bool(n.is_reduction())
                    rn = n.group[1][-1]
                    sym = bool(getattr(rn, "free_symbols", None))
                    leq = None
                    if red and sym:
                        try:
                            leq = bool(V.graph.sizevars.statically_known_leq(rn, 1024 * 32 * 16))
                        except Exception as e:  # noqa: BLE001
                            leq = repr(e)[:80]
                    desc.append({"red": red, "rnumel": str(rn)[:60], "sym": sym, "bounded": leq})
                groups = COMBO.setdefault("groups", [])
                if len(groups) < 30:
                    groups.append({"result": bool(r), "bench": bool(getattr(ic, "benchmark_combo_kernel", None)),
                                   "n": len(desc), "nodes": desc[:12]})
            except Exception as e:  # noqa: BLE001
                COMBO["group_desc_error"] = repr(e)[:200]
            return r
        Scheduler.speedup_by_combo_kernel = counted
    except Exception as e:  # noqa: BLE001
        COMBO["hook_error_speedup"] = repr(e)[:200]
    try:
        from torch._inductor.codegen.simd import SIMDScheduling
        orig2 = SIMDScheduling.codegen_combo_kernel

        @functools.wraps(orig2)
        def counted2(self, combo_kernel_node, *a, **k):
            COMBO["codegen_combo"] += 1
            try:
                COMBO["combo_subkernels"] += len(combo_kernel_node.get_subkernel_nodes())
            except Exception:
                pass
            return orig2(self, combo_kernel_node, *a, **k)
        SIMDScheduling.codegen_combo_kernel = counted2
    except Exception as e:  # noqa: BLE001
        COMBO["hook_error_codegen"] = repr(e)[:200]


def dynamo_counters():
    try:
        from torch._dynamo.utils import counters
        out = {k: dict(v) for k, v in counters.items() if k in ("stats", "graph_break", "recompiles", "inductor",
                                                                  "aot_autograd", "frames")}
        out["graph_break_total"] = sum(counters["graph_break"].values())
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}


def _sync():
    import torch
    torch.cuda.synchronize()


def run_sft():
    """PR #3681's own workload: Qwen3-0.6B full finetune through Unsloth's SFTTrainer, alpaca, seq 1024, bs 2, GA 4."""
    import torch
    from datasets import load_dataset
    from transformers import TrainerCallback
    from trl import SFTTrainer, SFTConfig
    t0 = time.time()
    model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 1024, load_in_4bit = False,
                                                   full_finetuning = True, dtype = torch.bfloat16)
    rec["load_secs"] = round(time.time() - t0, 1)
    ds = load_dataset("yahma/alpaca-cleaned", split = "train[:2000]")
    eos = tok.eos_token or ""
    ds = ds.map(lambda r: {"text": f"### Instruction:\n{r['instruction']}\n\n### Input:\n{r['input']}\n\n"
                                   f"### Response:\n{r['output']}{eos}"}, remove_columns = ds.column_names)
    steps, losses, step_secs = [], [], []

    class CB(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            _sync(); steps.append(time.perf_counter())

        def on_step_end(self, a, s, c, **k):
            _sync(); step_secs.append(round(time.perf_counter() - steps[-1], 4))
            rec.update(step_secs = step_secs, stage = f"step{len(step_secs) - 1}")
            if len(step_secs) == 1:
                rec["combo_after_step0"] = dict(COMBO); dump()

        def on_log(self, a, s, c, logs = None, **k):
            if logs and "loss" in logs:
                losses.append(float(logs["loss"])); rec["losses"] = losses

    cfg = SFTConfig(output_dir = os.path.join(os.getcwd(), "sft_out"), per_device_train_batch_size = 2,
                    gradient_accumulation_steps = 4, max_steps = args.steps, learning_rate = 2e-5, logging_steps = 1,
                    optim = "adamw_torch", bf16 = True, max_length = 1024, dataset_text_field = "text", seed = 3407,
                    report_to = "none", save_strategy = "no", packing = False, dataset_num_proc = 1,
                    warmup_steps = 0, lr_scheduler_type = "linear", weight_decay = 0.0)
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    rec["stage"] = "loaded"; dump()
    trainer.train()
    st = sorted(step_secs[10:]) or [float("nan")]
    rec.update(first_step = step_secs[0], steady_median = st[len(st) // 2], steady_mean = sum(st) / len(st),
               steady_n = len(st), combo = dict(COMBO),
               dynamo = dynamo_counters(), peak_mem_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
               finite = bool(losses) and all(x == x and abs(x) < 1e6 for x in losses), ok = True, stage = "done")
    dump()


def run_gptoss():
    """Random-weight gpt-oss with 20B expert sizes: short 16-bit LoRA (experts targeted), then greedy decode; the
    decode MoE (qlen 1, eval) is zoo's moe_forward_inference, compiled with combo kernels on cards over 40 GB."""
    import torch
    t0 = time.time()
    model, tok = FastLanguageModel.from_pretrained(args.moe_dir, max_seq_length = 512, load_in_4bit = False,
                                                   dtype = torch.bfloat16)
    model = FastLanguageModel.get_peft_model(
        model, r = 8, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth", random_state = 0)
    rec["load_secs"] = round(time.time() - t0, 1)
    try:
        rec["target_parameters"] = list(getattr(model.peft_config["default"], "target_parameters", None) or [])
    except Exception as e:  # noqa: BLE001
        rec["target_parameters"] = repr(e)[:200]
    try:
        import unsloth_zoo.temporary_patches.gpt_oss as go
        rec["gptoss_use_combo_kernels"] = getattr(go, "use_combo_kernels", None)
        rec["gptoss_fused_opts"] = {k: v for k, v in (getattr(go, "fused_torch_compile_options", {}) or {}).items()
                                    if "combo" in k}
    except Exception as e:  # noqa: BLE001
        rec["gptoss_use_combo_kernels"] = repr(e)[:200]
    rec["stage"] = "loaded"; dump()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-4)
    g = torch.Generator().manual_seed(1)
    dev = model.get_input_embeddings().weight.device
    losses, step_secs = [], []
    model.train()
    for step in range(args.steps):
        ids = torch.randint(10, 199000, (1, 256), generator = g).to(dev)
        _sync(); ts = time.perf_counter()
        out = model(input_ids = ids, labels = ids)
        out.loss.backward(); opt.step(); opt.zero_grad(set_to_none = True)
        _sync(); step_secs.append(round(time.perf_counter() - ts, 4)); losses.append(float(out.loss.detach()))
        rec.update(losses = losses, step_secs = step_secs, stage = f"step{step}")
    st = sorted(step_secs[3:]) or [float("nan")]
    rec.update(first_step = step_secs[0], steady_median = st[len(st) // 2], combo_train = dict(COMBO))
    dump()
    FastLanguageModel.for_inference(model)
    prompt = torch.randint(10, 199000, (1, 24), generator = torch.Generator().manual_seed(7)).to(dev)
    gen, gen_secs = [], []
    for i in range(3):
        _sync(); ts = time.perf_counter()
        with torch.no_grad():
            o = model.generate(input_ids = prompt, attention_mask = torch.ones_like(prompt), max_new_tokens = 32,
                               do_sample = False, use_cache = True)
        _sync(); gen_secs.append(round(time.perf_counter() - ts, 4))
        gen.append(o[0, prompt.shape[1]:].tolist())
        rec.update(gen_secs = gen_secs, stage = f"gen{i}")
        dump()
    rec.update(gen_tokens = gen[0], gen_repeat_identical = all(x == gen[0] for x in gen), gen_first = gen_secs[0],
               gen_steady = sorted(gen_secs[1:])[0], combo = dict(COMBO), dynamo = dynamo_counters(),
               peak_mem_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
               finite = all(x == x and abs(x) < 1e6 for x in losses), ok = True, stage = "done")
    dump()


try:
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch, unsloth_zoo, transformers
    hook_combo()
    rec["unsloth_zoo_file"] = unsloth_zoo.__file__
    rec["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                       "transformers": transformers.__version__, "unsloth": getattr(unsloth, "__version__", "?"),
                       "unsloth_zoo": getattr(unsloth_zoo, "__version__", "?")}
    try:
        import triton
        rec["versions"]["triton"] = triton.__version__
    except Exception as e:  # noqa: BLE001
        rec["versions"]["triton"] = "import failed: " + repr(e)[:120]
    rec["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    try:
        from unsloth_zoo.temporary_patches.common import get_torch_compile_options
        rec["compile_options_combo_on"] = {k: v for k, v in get_torch_compile_options(combo_kernels = True).items()
                                           if "combo" in k}
    except Exception as e:  # noqa: BLE001
        rec["compile_options_combo_on"] = {"error": repr(e)[:200]}
    rec["env"] = {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                                                  "UNSLOTH_COMPILE_LOCATION", "UNSLOTH_COMBO_KERNELS")}
    rec["stage"] = "imported"; dump()
    torch.manual_seed(0)
    t0 = time.time()
    if args.case == "full":
        model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length = 1024,
                                                       load_in_4bit = False, full_finetuning = True,
                                                       dtype = torch.bfloat16)
        bs, seq, lr = 2, 1024, 1e-5
    elif args.case == "moe":
        model, tok = FastLanguageModel.from_pretrained(args.moe_dir, max_seq_length = 512, load_in_4bit = False,
                                                       dtype = torch.bfloat16)
        model = FastLanguageModel.get_peft_model(
            model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = "unsloth", random_state = 0)
        try:
            rec["target_parameters"] = list(getattr(model.peft_config["default"], "target_parameters", None) or [])
        except Exception as e:  # noqa: BLE001
            rec["target_parameters"] = repr(e)[:200]
        bs, seq, lr = 2, 512, 1e-4
    elif args.case == "full_sft":
        run_sft(); raise SystemExit(0)
    elif args.case == "gptoss":
        run_gptoss(); raise SystemExit(0)
    else:
        raise SystemExit(f"unknown case {args.case}")
    rec["load_secs"] = round(time.time() - t0, 1)
    rec["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rec["stage"] = "loaded"; dump()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = lr)
    g = torch.Generator().manual_seed(1)
    vocab = min(int(getattr(model.config, "vocab_size", 32000) or 32000), 150000)
    dev = model.get_input_embeddings().weight.device
    batches = [torch.randint(10, vocab, (bs, seq), generator = g) for _ in range(args.steps)]
    model.train()
    losses, step_secs = [], []
    for step in range(args.steps):
        ids = batches[step].to(dev)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        out = model(input_ids = ids, labels = ids)
        out.loss.backward()
        opt.step(); opt.zero_grad(set_to_none = True)
        torch.cuda.synchronize()
        step_secs.append(round(time.perf_counter() - ts, 4))
        losses.append(float(out.loss.detach()))
        rec.update(losses = losses, step_secs = step_secs, stage = f"step{step}")
        if step == 0:
            rec["combo_after_step0"] = dict(COMBO); rec["dynamo_after_step0"] = dynamo_counters()
            dump()
    st = sorted(step_secs[5:]) or [float("nan")]
    rec.update(first_step = step_secs[0], steady_median = st[len(st) // 2], combo = dict(COMBO),
               dynamo = dynamo_counters(), peak_mem_gb = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
               finite = all(x == x and abs(x) < 1e6 for x in losses), ok = True, stage = "done")
except SystemExit as e:
    if e.code not in (0, None):
        rec.update(ok = False, error = f"SystemExit: {e.code}")
except BaseException as e:  # noqa: BLE001
    rec.update(ok = False, error = f"{type(e).__name__}: {e}"[:1500], where = traceback.format_exc()[-4000:],
               combo = dict(COMBO))
    try:
        rec["dynamo"] = dynamo_counters()
    except Exception:
        pass
dump()
sys.exit(0 if rec.get("ok") else 1)
