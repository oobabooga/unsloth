"""Q4X arm: one Qwen4-35B-A3B (tiny copy) training configuration, with a compile / kernel census.

load -> LoRA (FastModel defaults: attention, GDN, shared + routed experts, hc) -> N SFT steps on varying lengths
-> census: dynamo graph breaks / recompiles / unique graphs, profiled kernel families on one step, logits
materialised or not (fused CE), decoder-layer calls per step (GC recompute), lora_B moved per group, losses.
Writes <out>/result.json.
"""
import argparse, json, os, re, sys, time, traceback, collections

os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--api", default="fm", choices=["fm", "flm"])
ap.add_argument("--load", default="16bit")
ap.add_argument("--gguf-file", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--ga", type=int, default=1)
ap.add_argument("--seq", type=int, default=512)
ap.add_argument("--r", type=int, default=8)
ap.add_argument("--gc", default="unsloth")
ap.add_argument("--hooks", action="store_true", help="count decoder-layer calls (GC recompute)")
ap.add_argument("--dtype-probe", action="store_true", help="record in/out dtypes of every submodule of layers 0-1 on the first forward")
ap.add_argument("--profile-step", type=int, default=5)
ap.add_argument("--save", default="", help="adapter dir to save")
ap.add_argument("--merge", default="", help="merged_16bit dir")
ap.add_argument("--extra", default="{}", help="json kwargs for from_pretrained")
ap.add_argument("--peft-extra", default="{}")
ap.add_argument("--fixed-len", type=int, default=0)
ap.add_argument("--pad-multiple", type=int, default=0, help="SFTConfig pad_to_multiple_of (length buckets)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
T0 = time.time()
RES = {"name": args.name, "args": vars(args), "status": "STARTED",
       "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH_", "TORCH_LOGS"))}}


def log(*a):
    print(f"[{args.name} {time.time() - T0:6.0f}s]", *a, flush=True)


def dump():
    json.dump(RES, open(os.path.join(args.out, "result.json"), "w"), indent=1, default=str)


import torch  # noqa: E402
if os.environ.get("Q4X_ASSUME_DYNAMIC") == "1":
    # Every dim dynamic from the first compile: no static-then-dynamic recompile per frame.
    torch._dynamo.config.assume_static_by_default = False
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.memory_allocated = lambda *a, **k: 0

try:
    import unsloth  # noqa: F401
    import unsloth_zoo, transformers, trl, peft
    from unsloth import FastModel, FastLanguageModel
    RES["versions"] = {"unsloth_file": unsloth.__file__, "zoo_file": unsloth_zoo.__file__,
                       "transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__,
                       "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                       "cap": torch.cuda.get_device_capability() if torch.cuda.is_available() else None}
    log("VERSIONS", RES["versions"])

    kw = dict(max_seq_length=args.seq)
    if args.load == "16bit":
        kw.update(load_in_4bit=False, load_in_16bit=True)
    elif args.load == "4bit":
        kw.update(load_in_4bit=True)
    elif args.load == "fp8":
        kw.update(load_in_4bit=False, load_in_fp8=True)
    elif args.load == "fp8block":
        kw.update(load_in_4bit=False, load_in_fp8="block")
    elif args.load in ("int8", "bnb", "nvfp4", "mxfp4"):
        if args.load in ("nvfp4", "mxfp4"):
            kw.update(load_in_4bit=args.load)
        else:
            kw.update(load_in_4bit=False, load_in_8bit=args.load)
    elif args.load == "asis":
        kw.update(load_in_4bit=False)
    elif args.load == "none":
        pass
    if args.gguf_file:
        kw["gguf_file"] = args.gguf_file
    kw.update(json.loads(args.extra))
    API = FastModel if args.api == "fm" else FastLanguageModel
    model, tok = API.from_pretrained(args.model, **kw)
    inner_tok = getattr(tok, "tokenizer", tok)
    lt = collections.Counter(type(m).__name__ for _, m in model.named_modules()
                             if any(s in type(m).__name__ for s in ("Linear", "Experts", "Embedding", "Int8", "FP8", "Float8")))
    RES["load"] = {"class": type(model).__name__, "module_types": dict(lt),
                   "dtypes": dict(collections.Counter(str(p.dtype) for p in model.parameters())),
                   "experts_params": sorted({f"{n.split('.experts.')[-1] if '.experts.' in n else n.split('.')[-1]}:{tuple(p.shape)}:{p.dtype}"
                                             for n, p in model.named_parameters() if ".experts" in n})[:6],
                   "alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 3)}
    log("LOAD", RES["load"]); dump()

    pk = dict(r=args.r, lora_alpha=args.r * 2, lora_dropout=0, bias="none", random_state=3407,
              use_gradient_checkpointing={"unsloth": "unsloth", "true": True, "false": False}[args.gc])
    if args.api == "fm":
        pk.update(finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
                  finetune_mlp_modules=True)
    else:
        pk["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                                "in_proj_qkv", "in_proj_z", "out_proj"]
    pk.update(json.loads(args.peft_extra))
    model = API.get_peft_model(model, **pk)
    groups = collections.Counter()
    B0 = {}
    for n, p in model.named_parameters():
        if p.requires_grad:
            g = "other"
            for k in ("experts", "shared_expert", "indexer", "linear_attn", "self_attn", "ple", "hyper", "hc_", "router", "lm_head"):
                if k in n:
                    g = k; break
            groups[g] += 1
            if "lora_B" in n or "lora_b" in n.lower():
                B0[n] = p.detach().float().cpu().clone()
    RES["lora"] = {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "trainable_tensors_by_group": dict(groups), "lora_B": len(B0)}
    log("LORA", RES["lora"]); dump()

    # ---- probes
    top = model
    while hasattr(top, "base_model") and top is not top.base_model:
        top = top.base_model
        if hasattr(top, "model") and not hasattr(top, "base_model"):
            break
    LOGITS = []

    def logits_hook(mod, inp, out):
        lg = getattr(out, "logits", None)
        if lg is None:
            LOGITS.append(None)
        else:
            try:
                LOGITS.append(tuple(int(x) for x in lg.shape))
            except Exception:
                LOGITS.append("lazy:" + type(lg).__name__)
    hook_target = getattr(model, "base_model", model)
    hook_target = getattr(hook_target, "model", hook_target)
    hook_target.register_forward_hook(logits_hook)
    LAYER_CALLS = collections.Counter()
    layers = [m for n, m in model.named_modules() if re.search(r"layers\.\d+$", n) and "visual" not in n and "mtp" not in n]
    RES["n_layers"] = len(layers)
    if args.dtype_probe:
        RES["dtype_probe"] = []
        def _dt(x):
            if isinstance(x, torch.Tensor):
                return str(x.dtype).replace("torch.", "")
            if isinstance(x, (tuple, list)) and x:
                return _dt(x[0])
            return None
        for li in (0, 1):
            if li >= len(layers):
                break
            for n, sm in layers[li].named_modules():
                def _h(mod, a, kw, o, n=n, li=li):
                    if len(RES["dtype_probe"]) < 400:
                        first = a[0] if a else next((v for v in kw.values() if isinstance(v, torch.Tensor)), None)
                        RES["dtype_probe"].append([li, n or "<layer>", _dt(first), _dt(o)])
                sm.register_forward_hook(_h, with_kwargs=True)
    if args.hooks:
        for i, m in enumerate(layers):
            m.register_forward_pre_hook(lambda mod, a, i=i: LAYER_CALLS.update([i]))

    # ---- data: lengths vary per row (dynamic-shape / recompile check)
    import random
    rnd = random.Random(0)
    words = "the quick brown fox jumps over a lazy dog while seven bright stars watch quietly above".split()
    texts = []
    for i in range(args.steps * args.ga + 8):
        n = args.fixed_len or rnd.randint(20, max(21, args.seq // 3))
        q = " ".join(rnd.choice(words) for _ in range(rnd.randint(5, 15)))
        a = " ".join(rnd.choice(words) for _ in range(n))
        texts.append({"messages": [{"role": "user", "content": f"Repeat {i}: {q}"}, {"role": "assistant", "content": a}]})
    if not getattr(inner_tok, "chat_template", None):
        p = os.path.join(args.model if os.path.isdir(args.model) else os.path.dirname(args.model), "tokenizer-compat", "chat_template.jinja")
        if os.path.exists(p):
            inner_tok.chat_template = open(p).read()
        elif not os.path.isdir(args.model):
            try:
                from huggingface_hub import hf_hub_download
                inner_tok.chat_template = open(hf_hub_download(args.model, "tokenizer-compat/chat_template.jinja")).read()
            except Exception as e:
                log("no chat template:", e)
    RES["chat_template"] = bool(getattr(inner_tok, "chat_template", None))
    texts = [{"text": inner_tok.apply_chat_template(t["messages"], tokenize=False)} for t in texts]
    from datasets import Dataset
    ds = Dataset.from_list(texts)

    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    STEP = {"i": 0, "calls": [], "t": []}
    PROF = {}

    class CB(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            LAYER_CALLS.clear(); STEP["t0"] = time.time()
            if s.global_step + 1 == args.profile_step:
                from torch.profiler import profile, ProfilerActivity
                PROF["p"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                PROF["p"].__enter__()

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize()
            STEP["t"].append(round(time.time() - STEP["t0"], 3))
            STEP["calls"].append(sum(LAYER_CALLS.values()))
            if "p" in PROF and s.global_step == args.profile_step:
                PROF["p"].__exit__(None, None, None)
                ev = PROF.pop("p").key_averages()
                cuda, cpu = collections.Counter(), collections.Counter()
                for e in ev:
                    dt = getattr(e, "device_type", None)
                    if str(dt).endswith("CUDA"):
                        cuda[e.key[:110]] += e.count
                    else:
                        cpu[e.key[:110]] += e.count
                RES["prof_cuda_top"] = cuda.most_common(60)
                keys = ("grouped", "unsloth", "checkpoint", "Compiled", "fused", "cross_entropy", "nf4", "int8",
                        "fp8", "float8", "scaled_mm", "manual", "chunk", "triton", "flex", "sdpa", "attention",
                        "Backward", "_to_copy", "dequant", "gguf")
                RES["prof_cpu_sel"] = sorted([(k, v) for k, v in cpu.items() if any(s.lower() in k.lower() for s in keys)],
                                             key=lambda x: -x[1])[:80]
                RES["prof_n_kernels"] = sum(cuda.values())
                dump()

    cfg = SFTConfig(output_dir=os.path.join(args.out, "trainer"), per_device_train_batch_size=1,
                    gradient_accumulation_steps=args.ga, max_steps=args.steps, learning_rate=5e-4, warmup_steps=0,
                    logging_steps=1, optim="adamw_torch", seed=3407, report_to="none", save_strategy="no",
                    **({"pad_to_multiple_of": args.pad_multiple} if args.pad_multiple else {}),
                    bf16=os.environ.get("Q4X_FP32") != "1" and ((torch.cuda.is_available() and torch.cuda.is_bf16_supported()) or os.environ.get("Q4X_CPU_BF16") == "1"),
                    fp16=os.environ.get("Q4X_FP32") != "1" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported(), max_length=args.seq, dataset_text_field="text", packing=False, dataset_num_proc=1)
    trainer = SFTTrainer(model=model, train_dataset=ds, processing_class=inner_tok, args=cfg, callbacks=[CB()])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        PEAK0 = torch.cuda.memory_allocated()
    out = trainer.train()
    if torch.cuda.is_available():
        RES["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        RES["peak_over_start_gb"] = round((torch.cuda.max_memory_allocated() - PEAK0) / 2**30, 3)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    gn = [h.get("grad_norm") for h in trainer.state.log_history if "loss" in h]
    moved = collections.Counter(); total = collections.Counter()
    for n, p in model.named_parameters():
        if n in B0:
            g = "other"
            for k in ("experts", "shared_expert", "indexer", "linear_attn", "self_attn", "ple", "hyper", "hc_", "lm_head"):
                if k in n:
                    g = k; break
            total[g] += 1
            if (p.detach().float().cpu() - B0[n]).abs().max().item() > 0:
                moved[g] += 1
    from torch._dynamo.utils import counters
    RES["train"] = {"losses": losses, "grad_norms": gn, "step_s": STEP["t"], "layer_calls_per_step": STEP["calls"],
                    "logits_shapes": collections.Counter(str(x) for x in LOGITS).most_common(5),
                    "lora_B_moved": {g: f"{moved[g]}/{total[g]}" for g in total},
                    "finite": all(l == l and abs(l) < 1e6 for l in losses)}
    RES["dynamo"] = {k: dict(v) for k, v in counters.items() if k in ("graph_break", "stats", "recompiles", "unimplemented", "frames", "inductor")}
    RES["dynamo"]["graph_break_total"] = sum(counters["graph_break"].values())
    try:
        try:
            import unsloth_zoo.sparse_attention as _spa
            RES["sparse_attn"] = {k: v for k, v in _spa.SPARSE_ATTN_STATS.items() if v}
        except Exception as e:
            RES["sparse_attn"] = repr(e)
        import unsloth_zoo.saved_attention as _sa
        RES["saved_attention"] = dict(_sa.SAVED_ATTENTION_STATS)
        RES["saved_attention_budget_live"] = {str(k): v.live for k, v in _sa._BUDGETS.items()}
    except Exception as e:
        RES["saved_attention"] = repr(e)
    try:
        from unsloth_zoo.temporary_patches import moe_gc_keep_base as _kb
        RES["keep_base"] = dict(_kb.KEEP_BASE_STATS)
    except Exception:
        pass
    log("TRAIN", json.dumps(RES["train"], default=str)[:3000])
    log("DYNAMO graph_break_total", RES["dynamo"]["graph_break_total"], "stats", dict(counters["stats"]))
    RES["status"] = "TRAINED"; dump()

    if args.save or args.merge:
        ids = inner_tok("The quick brown fox jumps over the lazy dog. " * 6, return_tensors="pt").input_ids.to(next(model.parameters()).device)
        model.eval()
        with torch.no_grad():
            from unsloth import FastModel as _FM
            ref = model(input_ids=ids).logits.float().cpu()
        torch.save({"ids": ids.cpu(), "logits": ref}, os.path.join(args.out, "ref_logits.pt"))
        if args.save:
            model.save_pretrained(args.save); inner_tok.save_pretrained(args.save)
        if args.merge:
            model.save_pretrained_merged(args.merge, tok, save_method="merged_16bit")
            RES["merged_files"] = sorted(os.listdir(args.merge))
        RES["status"] = "SAVED"; dump()
    RES["status"] = "PASS"
except Exception as e:
    RES["status"] = "FAIL"
    RES["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    RES["tb"] = traceback.format_exc()[-4000:]
    log("FAIL", RES["error"], RES["tb"][-2500:])
dump()
log("DONE", RES["status"])
sys.stdout.flush(); sys.stderr.flush()
os._exit(0 if RES["status"] == "PASS" else 3)
