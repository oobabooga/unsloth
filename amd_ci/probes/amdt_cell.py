"""One Unsloth training flow in one process: plain step times first, then a torch.profiler window. JSON to --out."""
import time
T0 = time.perf_counter()
import argparse, json, math, os, sys, traceback
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--cell", required = True, choices = ["sft", "sftpack", "dpo", "grpo"])
ap.add_argument("--model", required = True)
ap.add_argument("--kind", default = "16bit", choices = ["16bit", "4bit", "gguf", "fp8"])
ap.add_argument("--gguf-file", default = "")
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 14)
ap.add_argument("--prof", type = int, default = 3, help = "profiled steps at the end, 0 = none")
ap.add_argument("--bs", type = int, default = 2)
ap.add_argument("--seq", type = int, default = 1024)
ap.add_argument("--join", type = int, default = 4)
ap.add_argument("--new", type = int, default = 256)
ap.add_argument("--multimodal", action = "store_true")
ap.add_argument("--optim", default = "adamw_8bit")
ap.add_argument("--cpu", action = "store_true")
ap.add_argument("--fixed", action = "store_true", help = "learning rate 0 and random LoRA B: every step is comparable between kernels")
ap.add_argument("--dtype", default = "")
ap.add_argument("--shift", type = int, default = 0, help = "seed: LoRA A times (1 + 1e-3 noise), less than one bf16 rounding step")
ap.add_argument("--keep-trace", action = "store_true")
a = ap.parse_args()
res = {"args": vars(a), "ok": False, "phase_s": {}, "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH", "TORCH_", "HIP_", "HSA"))}}


def dump():
    m = sys.modules.get('unsloth.kernels.rocm_attention')
    b = sys.modules.get('unsloth_zoo.rocm_blas')
    res['blas'] = {**{k: str(v) for k, v in b.ROCM_BLAS_STATE.items()}, 'now': str(torch.backends.cuda.preferred_blas_library())} if b and torch.version.hip else None
    u = sys.modules.get('unsloth.kernels.utils')
    res['dec_dense'] = dict(getattr(u, 'DECODE_DENSE_STATS', {}) or {})
    m = sys.modules.get('unsloth.kernels.nf4_lora_rows_hip')
    res['lora_rows'] = dict(m.STATS, failed = str(m._FAILED)[:300]) if m else None
    res['open_files'] = len(os.listdir('/proc/self/fd')) if os.path.isdir('/proc/self/fd') else None; print('OPENFILES', res['open_files'], flush = True)
    m = sys.modules.get('unsloth.kernels.gguf_lora_rows_hip')
    res['gguf_rows'] = dict(m.STATS, failed = str(m._FAILED)[:300]) if m else None; print('GGUFROWS', res['gguf_rows'], flush = True)
    m = sys.modules.get('unsloth.kernels.rocm_attention')
    res['tiled'] = dict(m.ROCM_TILED_STATS) if m else None   # did our kernel run
    m = sys.modules.get('gen_proto'); g = sys.modules.get('unsloth.models._generic_decode_graphs'); q = [sys.modules.get('unsloth.kernels.' + n) for n in ('nf4_generic_decode', 'radeon_generic_decode')]; res['generic'] = [dict(getattr(m_, 'GENERIC_NF4_DECODE_STATS', None) or getattr(m_, 'RADEON_GENERIC_DECODE_STATS', {})) if m_ else None for m_ in q]; print('GENERIC', res['generic'], flush = True); res['proto'] = {'stats': dict(m.STATS) if m else None, 'plans': dict(g.PLANS) if g else None}; print('PROTO', res['proto'], flush = True)
    m = sys.modules.get('unsloth.kernels.rocm_token_attention'); res['token_attention'] = dict(m.STATS) if m else None; print('TOKENATT', res['token_attention'], flush = True)
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1, default = str)


def phase(n):
    res["phase_s"][n] = round(time.perf_counter() - T0, 2)
    print(f"[amdt] {n} {res['phase_s'][n]}", flush = True)
    dump()


if a.cpu: import cpu_shim
import unsloth
from unsloth import FastLanguageModel, FastModel
import torch, transformers, trl, peft, datasets, unsloth_zoo
CUDA = torch.cuda.is_available()
assert CUDA or a.cpu, "no GPU"
P = torch.cuda.get_device_properties(0) if CUDA else None
try:
    import triton
    tv = triton.__version__
except Exception as e:
    tv = repr(e)[:80]
res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda, "triton": tv, "tf": transformers.__version__,
                   "trl": trl.__version__, "peft": peft.__version__, "gpu": P.name if P else None, "arch": getattr(P, "gcnArchName", None),
                   "bf16": bool(unsloth.is_bfloat16_supported()), "core": unsloth.__file__, "zoo": unsloth_zoo.__file__}
phase("import")
R = 16
sync = (lambda: torch.cuda.synchronize()) if CUDA else (lambda: None)


class Steps(transformers.TrainerCallback):
    def __init__(self):
        self.t, self.p, self.mem = [], None, []

    def on_train_begin(self, *_, **k):
        sync()
        self.begin = time.perf_counter()

    def on_step_begin(self, args, state, control, **k):
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        if a.prof and state.global_step == a.steps - a.prof:
            from torch.profiler import profile, ProfilerActivity as A
            sync()
            self.p = profile(activities = [A.CPU] + ([A.CUDA] if CUDA else []), record_shapes = True)
            self.p.__enter__()
            self.pt0 = time.perf_counter()

    def on_step_end(self, args, state, control, **k):
        sync()
        self.t.append(time.perf_counter())
        if CUDA:
            self.mem.append(round(torch.cuda.max_memory_allocated() / 2**20))
        if len(self.t) == 1:
            phase("first_step")
        if self.p is not None and state.global_step == a.steps:
            res["profiled_step_ms"] = round((time.perf_counter() - self.pt0) * 1e3 / a.prof, 2)
            self.p.__exit__(None, None, None)
            self.done, self.p = self.p, None


def rows(tok, n):
    d = datasets.load_dataset("openai/gsm8k", "main", split = "train").select(range(n))
    return [tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": s}], tokenize = False)
            for q, s in zip(d["question"], d["answer"])]


def linear_flops(model):
    """params of the frozen projection matrices, for the ideal time: 2 flop x params x tokens per pass."""
    n = 0
    for name, m in model.named_modules():
        b = getattr(m, "base_layer", None)
        if b is not None and hasattr(m, "lora_A"):
            n += getattr(b, "in_features", 0) * getattr(b, "out_features", 0)
    return n


def main():
    cls = FastModel if a.multimodal else FastLanguageModel
    kw = {"load_in_4bit": a.kind == "4bit", **({"load_in_fp8": True} if a.kind == "fp8" else {})}
    if a.cpu: kw["use_gradient_checkpointing"] = True
    if a.gguf_file:
        kw["gguf_file"], kw["gguf_packed"] = a.gguf_file, True   # without it the blocks are loaded as 16-bit
    model, tok = cls.from_pretrained(a.model, max_seq_length = max(a.seq, 1024), dtype = getattr(torch, a.dtype) if a.dtype else None, **kw)
    inner_tok = getattr(tok, "tokenizer", tok)
    phase("load")
    lora = dict(r = R, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407, use_gradient_checkpointing = True if a.cpu else {"1": True, "0": False}.get(os.environ.get("GC", ""), "unsloth"))
    if not a.multimodal:
        lora["target_modules"] = os.environ.get("TARGETS", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(",")
    else:
        lora.update(finetune_vision_layers = False, finetune_language_layers = True)
    model = cls.get_peft_model(model, **lora)
    if os.environ.get("FASTGEN") or os.environ.get("LINTIME"): import gen_proto; gen_proto.install()
    if a.fixed:
        torch.manual_seed(1)
        with torch.no_grad():
            for n_, p_ in model.named_parameters():
                if "lora_B" in n_: p_.copy_(torch.randn(p_.shape, dtype = torch.float32).to(p_) * 0.02)
    if a.shift:
        g_ = torch.Generator().manual_seed(a.shift)
        with torch.no_grad():
            for n_, p_ in model.named_parameters():
                if "lora_A" in n_: p_.mul_(1 + 1e-3 * torch.randn(p_.shape, generator = g_).to(p_))
    res["base_linear_params"] = linear_flops(model)
    res["vocab"] = V = int(model.get_input_embeddings().weight.shape[0])
    res["dtype"] = str(model.dtype)
    import collections
    res["kinds"] = dict(collections.Counter(type(m).__name__ for m in model.modules() if "inear" in type(m).__name__))
    if a.dtype == "float32":
        global true_fp32; import true_fp32; true_fp32.force(model, stamp = not os.environ.get("AMDT_NO_STAMP"))
    phase("peft")
    base = dict(per_device_train_batch_size = a.bs, gradient_accumulation_steps = 1, warmup_steps = 2, max_steps = a.steps,
                learning_rate = 0.0 if a.fixed else 2e-4, logging_steps = 1, optim = a.optim, weight_decay = 0.01, seed = 3407, report_to = "none",
                save_strategy = "no", output_dir = a.out + "_t")
    n = a.steps * a.bs
    if a.cell in ("sft", "sftpack"):
        from trl import SFTConfig, SFTTrainer
        t = rows(tok if not a.multimodal else inner_tok, min(7000, n * a.join * (4 if a.cell == "sftpack" else 1)))
        if a.cell == "sft":
            t = ["\n".join(t[i * a.join:(i + 1) * a.join]) for i in range(n)]
        ds = datasets.Dataset.from_dict({"text": t})
        cfg = SFTConfig(dataset_text_field = "text", packing = a.cell == "sftpack", **base)
        tr = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = cfg)
    elif a.cell == "dpo":
        unsloth.PatchDPOTrainer()
        from trl import DPOConfig, DPOTrainer
        t = rows(inner_tok, 3 * n)
        ds = datasets.Dataset.from_dict({"prompt": t[:n], "chosen": t[n:2 * n], "rejected": t[2 * n:]})
        tr = DPOTrainer(model = model, ref_model = None, args = DPOConfig(max_length = 1024, beta = 0.1, **base), train_dataset = ds,
                        processing_class = inner_tok)
    else:
        from trl import GRPOConfig, GRPOTrainer
        d = datasets.load_dataset("openai/gsm8k", "main", split = "train").select(range(64))
        ds = datasets.Dataset.from_list([{"prompt": [{"role": "user", "content": q}]} for q in d["question"]])
        new = a.new
        base.update(per_device_train_batch_size = int(os.environ.get("GRPO_ROWS", "4")), learning_rate = 5e-6)
        cfg = GRPOConfig(num_generations = 4, max_completion_length = new, max_prompt_length = 256, temperature = 1.0,
                         generation_kwargs = {"min_new_tokens": new}, **base)

        def digits(completions, **k):
            return [sum(ch.isdigit() for ch in (c[0]["content"] if isinstance(c, list) else c)) / 100.0 for c in completions]
        tr = GRPOTrainer(model = model, processing_class = tok, reward_funcs = [digits], args = cfg, train_dataset = ds)
        gen, res["gen_s"] = model.generate, []

        def timed(*x, **k):
            sync()
            if cb.p is not None:   # a trace of all tokens is over 1 GB of JSON (killed a 1-core pod): profile 48, scale by the plain steps
                import copy
                g = k.get("generation_config") or model.generation_config
                k["generation_config"] = g = copy.deepcopy(g)
                g.max_new_tokens = g.min_new_tokens = res["prof_new"] = min(48, a.new)
            t0 = time.perf_counter()
            with torch.profiler.record_function("AMDT_gen"):
                o = gen(*x, **k)
                sync()
            res["gen_s"].append(round(time.perf_counter() - t0, 4))
            if os.environ.get("LINTIME"): import gen_proto; res.setdefault("lin_ms", []).append(gen_proto.linear_ms()); print("LINMS", res["lin_ms"][-1], "of", res["gen_s"][-1], "s", flush = True)
            return o
        model.generate = timed
    il, tokens = tr.compute_loss, []

    def cl(m, inputs, *x, **k):
        ids = None
        if isinstance(inputs, dict):
            ids = next((inputs[q] for q in ("input_ids", "chosen_input_ids", "completion_ids", "prompt_ids") if q in inputs), None)
        tokens.append(list(ids.shape) if ids is not None and hasattr(ids, "shape") else None)
        with torch.profiler.record_function("AMDT_fwd"):
            return il(m, inputs, *x, **k)
    tr.compute_loss = cl
    cb = Steps()
    tr.add_callback(cb)
    if os.environ.get("DUMP"):   # the first weights and gradients, to compare separate processes bit for bit
        P_ = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        class Dump(transformers.TrainerCallback):
            def on_train_begin(self, *_, **k): torch.save({n: p.detach().cpu().clone() for n, p in P_}, os.environ["DUMP"] + ".start.pt")
            def on_pre_optimizer_step(self, args, state, control, **k):
                if state.global_step < 2: torch.save({n: p.grad.detach().cpu().clone() for n, p in P_ if p.grad is not None}, os.environ["DUMP"] + f".g{state.global_step}.pt")
        tr.add_callback(Dump())
    if a.dtype == "float32" and not os.environ.get("AMDT_NO_STAMP"): true_fp32.trainer(tr)
    phase("trainer")
    tr.train()
    phase("train_end")
    if a.dtype == "float32": res["precision_seen"] = true_fp32.check()
    d = [y - x for x, y in zip([cb.begin] + cb.t[:-1], cb.t)]
    plain = d[2 if a.cell != "grpo" else 1:a.steps - a.prof] or d
    s = sorted(plain)
    res.update(step_ms = [round(x * 1e3, 1) for x in d], median_ms = round(s[len(s) // 2] * 1e3, 2), min_ms = round(s[0] * 1e3, 2),
               peak_mb = max(cb.mem or [0]), batch_shapes = tokens, attn = str(getattr(tr.model.config, "_attn_implementation", None)))
    lg = [h for h in tr.state.log_history if "loss" in h]
    res["loss"] = [round(float(h["loss"]), 5) for h in lg]
    res["gnorm"] = [round(float(h.get("grad_norm") or 0), 4) for h in lg]
    try:
        from torch._dynamo.utils import counters
        res["compile"] = {"graphs": counters["stats"].get("unique_graphs", 0), "breaks": int(sum(counters["graph_break"].values())),
                          "recompiles": int(sum(counters["recompiles"].values()))}
        m = sys.modules.get("unsloth.models._block_compile")
        res["compile"]["state"] = {k: str(v)[:200] for k, v in (getattr(m, "_CUDAGRAPH_STATE", {}) or {}).items()} if m else None
    except Exception as e:
        res["compile"] = repr(e)
    for mod, attr in (("unsloth.kernels.rocm_skinny_linear", "STATS"), ("unsloth_zoo.rocm_blas", "ROCM_BLAS_STATE"), ("unsloth_zoo.saved_attention", "STATS")):
        try:
            res[mod] = {k: str(v) for k, v in getattr(sys.modules[mod], attr).items()}
        except Exception as e:
            res[mod] = repr(e)[:100]
    try:
        res["blas"] = str(torch.backends.cuda.preferred_blas_library())
        if torch.version.hip:
            from unsloth.utils.rocm_sdpa_check import rocm_sdpa_verdict
            res["sdpa"] = {k: str(v)[:200] for k, v in rocm_sdpa_verdict(0).items()}
    except Exception as e:
        res["sdpa"] = repr(e)[:200]
    dump()
    if a.prof:
        from trace_split import split
        f = a.out + ".trace.json"
        cb.done.export_chrome_trace(f)
        res["trace_mb"] = round(os.path.getsize(f) / 2**20)
        try:
            res["split"] = split(f, V, R, a.prof)
            bad = not res["split"]["class_ms"] or res["split"]["unmapped"] > 100
        except Exception:
            res["split_error"], bad = traceback.format_exc()[-1500:], True
        if a.keep_trace or (bad and CUDA):
            os.system(f"gzip -f {f}")
        else:
            os.remove(f)
    phase("split")


try:
    main()
    res["ok"] = True
except Exception as e:
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["tb"] = traceback.format_exc()[-5000:]
    traceback.print_exc()
dump()
sys.stdout.flush()
os._exit(0 if res["ok"] else 1)
