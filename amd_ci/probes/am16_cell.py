#!/usr/bin/env python3
"""One arm: Qwen3 (1.7B / 4B) bf16 LoRA SFT on ROCm. Observes per-step seconds, peak memory, Dynamo counters,
and a torch.profiler trace of a few steady steps: top device kernels, top CPU ops, kernel count, GPU busy time.
Observes only; writes JSON to --out."""
import argparse, collections, faulthandler, json, os, sys, time, traceback
faulthandler.enable(all_threads = True)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--model", default = "unsloth/Qwen3-1.7B")
ap.add_argument("--steps", type = int, default = 25)
ap.add_argument("--prof-steps", type = int, default = 3)
ap.add_argument("--seq", type = int, default = 1024)
ap.add_argument("--bs", type = int, default = 2)
ap.add_argument("--optim", default = "adamw_8bit")
ap.add_argument("--packing", action = "store_true")
ap.add_argument("--host-grow-gb", type = float, default = 0.0)
ap.add_argument("--grow-at", type = int, default = 6)
ap.add_argument("--full-ft", action = "store_true")
ap.add_argument("--load-4bit", action = "store_true")
ap.add_argument("--markers", type = int, default = 0, help = "record host/GPU marker pairs on the last N steps")
a = ap.parse_args()
res = {"stage": "start", "argv": sys.argv[1:], "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH_", "TORCH", "AM12_"))}}


def save():
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, default = str)


try:
    t0 = time.time()
    if os.environ.get("AM14_LATE_ENV") == "torch":
        import torch as _t0
        os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    res["import_s"] = round(time.time() - t0, 1)
    res.update(unsloth_file = unsloth.__file__, torch = torch.__version__, hip = torch.version.hip,
               device = torch.cuda.get_device_name(0), arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "?"))
    try:
        import triton
        res["triton"] = triton.__version__
    except Exception as e:
        res["triton"] = repr(e)[:100]
    for m in ("transformers", "trl", "peft", "bitsandbytes", "unsloth_zoo"):
        try:
            res[m] = __import__(m).__version__
        except Exception as e:
            res[m] = "none " + repr(e)[:80]
    GCN = [0]
    try:
        import unsloth_zoo.gradient_checkpointing as _zgc
        _F = _zgc.UnslothCheckpointFunction
        _orig_apply = _F.apply.__func__ if hasattr(_F.apply, "__func__") else _F.apply

        def _counting_apply(cls, *a_, **k_):
            GCN[0] += 1
            return _orig_apply(cls, *a_, **k_)
        _F.apply = classmethod(_counting_apply)
        res["gc_hook"] = True
    except Exception as e:
        res["gc_hook"] = repr(e)[:200]
    GCDIAG = []
    HOLD = []

    def gc_state(model):
        d = {"gc_calls": GCN[0]}
        try:
            d["mem_get_info"] = [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()]
            d["alloc_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        except Exception as e:
            d["mem_err"] = repr(e)[:100]
        for m in model.modules():
            sk = m.__dict__.get("_unsloth_auto_skip")
            if sk is not None:
                d["applied"] = sk.applied; d["planned"] = sk.planned
                d["kept_n"] = None if sk.kept is None else len(sk.kept)
                d["sizing"] = {k: (round(v / 2**30, 3) if isinstance(v, (int, float)) and abs(v) > 2**20 else v) for k, v in (sk.sizing or {}).items()}
                d["handles"] = len(sk.handles); d["forwards"] = sk.forwards
                break
        try:
            from unsloth.models._utils import find_decoder_layers
            ls = find_decoder_layers(model)
            d["layers_gc_true"] = sum(bool(getattr(l, "gradient_checkpointing", False)) for l in ls)
        except Exception as e:
            d["layers_err"] = repr(e)[:100]
        return d
    res["stage"] = "load"; save()
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(model_name = a.model, max_seq_length = a.seq, load_in_4bit = a.load_4bit,
                                                   dtype = torch.bfloat16, full_finetuning = a.full_ft)
    if not a.full_ft:
        model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing = "unsloth", random_state = 3407)
    res["load_s"] = round(time.time() - t, 1)
    try:
        res["attn_impl"] = getattr(model.config, "_attn_implementation", None)
    except Exception:
        pass
    from datasets import Dataset
    words = ("the quick brown fox jumps over the lazy dog while seven wizards quietly judge boxing matches "
             "under a pale moon and rivers carry stones toward distant valleys").split()
    texts = []
    for i in range(400):
        n = 300 + (i * 97) % 900
        texts.append(" ".join(words[(i * 7 + j * 3) % len(words)] for j in range(n)))
    ds = Dataset.from_dict({"text": texts})
    from trl import SFTTrainer, SFTConfig
    from transformers import TrainerCallback
    from torch._dynamo.utils import counters
    steps, toks = [], []
    prof_from = a.steps - a.prof_steps
    PROF = {}

    MK = {"on": False, "cur": [], "steps": []}
    ALS = []

    def mark(tag):
        if MK["on"]:
            e = torch.cuda.Event(enable_timing = True); e.record()
            MK["cur"].append((tag, time.perf_counter(), e))
    if a.markers:
        from unsloth.models._utils import find_decoder_layers
        _ls = find_decoder_layers(model)
        for _i, _l in enumerate(_ls):
            _l.register_forward_pre_hook(lambda m, inp, _i = _i: mark(f"L{_i}"))
        _ls[-1].register_forward_hook(lambda m, inp, out: mark("Lend"))

        def _bw_hook(tag):
            def fh(m, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                if MK["on"] and torch.is_tensor(t) and t.requires_grad:
                    t.register_hook(lambda g: (mark(tag), None)[1])
            return fh
        for _i, _l in enumerate(_ls):
            _l.register_forward_hook(_bw_hook(f"B{_i}"))
        _norm = None
        for _n, _m in model.named_modules():
            if _n.endswith("model.norm"):
                _norm = _m
        if _norm is not None:
            _norm.register_forward_hook(lambda m, inp, out: mark("normF"))
            _norm.register_forward_hook(_bw_hook("normB"))
        _emb = model.get_input_embeddings()
        _emb.register_forward_hook(lambda m, inp, out: mark("embF"))

    class CB(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **k):
            mark("opt0")

        def on_optimizer_step(self, args, state, control, **k):
            mark("opt1")

        def on_step_begin(self, args, state, control, **k):
            torch.cuda.synchronize(); self.t = time.time()
            if a.markers and state.global_step >= a.steps - a.markers:
                MK["on"] = True; MK["cur"] = []; mark("begin")
            if state.global_step == prof_from and a.prof_steps > 0:
                from torch.profiler import profile, ProfilerActivity
                PROF["p"] = profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes = False)
                PROF["p"].__enter__(); PROF["t0"] = time.time()

        def on_step_end(self, args, state, control, **k):
            mark("end")
            torch.cuda.synchronize(); steps.append(round(time.time() - self.t, 4))
            try:
                ms_ = torch.cuda.memory_stats()
                ALS.append([ms_.get(k, None) for k in ("num_device_alloc", "num_device_free", "num_alloc_retries", "segment.all.current", "reserved_bytes.all.current", "num_sync_all_streams")])
                res["alloc_stats"] = ALS
            except Exception as e:
                res["alloc_stats_err"] = repr(e)[:200]
            if MK["on"] and MK["cur"]:
                h0, e0 = MK["cur"][0][1], MK["cur"][0][2]
                MK["steps"].append([(tg, round((h - h0) * 1e3, 3), round(e0.elapsed_time(e), 3)) for tg, h, e in MK["cur"]])
                MK["on"] = False; res["markers"] = MK["steps"]
            print(f"STEPTIME {state.global_step} {steps[-1]:.3f}", flush = True)
            if a.host_grow_gb and state.global_step == a.grow_at:
                # Another program (or this one: a dataset, an eval set) takes host RAM mid-run.
                HOLD.append(torch.ones(int(a.host_grow_gb * 2**30) // 4, dtype = torch.float32))
                res["grew_at"] = state.global_step
            if state.global_step <= 8 or state.global_step % 5 == 0:
                GCDIAG.append((state.global_step, gc_state(model))); res["gc_diag"] = GCDIAG
            if "p" in PROF and state.global_step == a.steps:
                PROF["wall"] = time.time() - PROF["t0"]
                PROF["p"].__exit__(None, None, None)
            res["step_s"] = steps; save()

    cfg = SFTConfig(dataset_text_field = "text", max_length = a.seq, per_device_train_batch_size = a.bs,
                    gradient_accumulation_steps = 1, max_steps = a.steps, learning_rate = 2e-4, logging_steps = 1,
                    optim = a.optim, seed = 3407, output_dir = "outputs", report_to = "none",
                    lr_scheduler_type = "linear", warmup_steps = 1, bf16 = True, dataloader_num_workers = 0,
                    dataset_num_proc = 1, packing = a.packing, save_strategy = "no")
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg, callbacks = [CB()])
    res["stage"] = "train"; save()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    tr.train()
    res["train_s"] = round(time.time() - t, 1)
    res["losses"] = [h["loss"] for h in tr.state.log_history if "loss" in h]
    res["step_s"] = steps
    st = steps[3:prof_from] if prof_from > 4 else steps[1:]
    st = sorted(st)
    res["steady_median_s"] = st[len(st) // 2] if st else None
    res["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    res["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    res["dynamo_counters"] = {k: dict(v) for k, v in counters.items() if v}
    if "p" in PROF:
        p = PROF["p"]
        ka = p.key_averages()
        dev_attr = "self_device_time_total" if hasattr(ka[0], "self_device_time_total") else "self_cuda_time_total"
        rows = []
        for e in ka:
            rows.append((e.key, getattr(e, dev_attr, 0) or 0, e.self_cpu_time_total, e.count))
        n = a.prof_steps
        dev = sorted([r for r in rows if r[1] > 0], key = lambda r: -r[1])
        res["prof"] = {
            "wall_s_per_step": round(PROF["wall"] / n, 4),
            "device_busy_s_per_step": round(sum(r[1] for r in dev) / 1e6 / n, 4),
            "top_device": [(k[:140], round(d / 1e3 / n, 3), c // n) for k, d, _, c in dev[:60]],
            "top_cpu_self": [(k[:140], round(cpu / 1e3 / n, 3), c // n) for k, _, cpu, c in sorted(rows, key = lambda r: -r[2])[:50]],
        }
        # Kernel launches per step: count device events in the trace.
        try:
            evs = [e for e in p.events() if getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA")]
            res["prof"]["device_events_per_step"] = len(evs) // n
        except Exception as e:
            res["prof"]["device_events_err"] = repr(e)[:200]
    try:
        res["blas_lib"] = str(torch.backends.cuda.preferred_blas_library())
        from unsloth_zoo.rocm_blas import ROCM_BLAS_STATE
        res["rocm_blas_state"] = dict(ROCM_BLAS_STATE)
    except Exception as e:
        res["blas_lib_err"] = repr(e)[:200]
    res["alloc_env"] = {k: os.environ.get(k) for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_BLAS_PREFER_HIPBLASLT", "DISABLE_ADDMM_HIP_LT")}
    import hashlib
    h = hashlib.sha256()
    for n_, p_ in sorted(model.named_parameters(), key = lambda kv: kv[0]):
        if p_.requires_grad:
            h.update(p_.detach().float().cpu().numpy().tobytes())
    res["lora_sha"] = h.hexdigest()[:16]
    res["stage"] = "done"
except BaseException as e:
    res["error"] = repr(e)[:1500]
    res["traceback"] = traceback.format_exc()[-4000:]
save()
