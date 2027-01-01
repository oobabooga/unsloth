# cell.py KIND DIR FMT TAG : one cell. KIND-ram: layers in the PC's memory, a card of CARD_GIB, accumulation 4; -mix / -gc: two layers / no layer without checkpointing; -tri: experts on the Triton kernels; -map: device_map "auto" with 4 GiB; -f16. KIND sft (12 steps, save, load again), grpo (8 steps of 4 answers) or dpo (8 steps); layers compiled as by default. Prints one line CELL {json}
import json, os, sys, time, math, traceback; T0 = time.time()
CPU = os.environ.get("FST_CPU") == "1"   # rehearsal of this script without a card
if CPU: sys.path[:0] = os.environ["FST_TESTS"].split(":"); import _zoo_aggressive_cuda_spoof as spoof; spoof.apply()
OPT_ = sys.argv[1].split("-")[1:]
if "tri" in OPT_: os.environ["UNSLOTH_MOE_BACKEND"] = "unsloth_triton"
if "mix" in OPT_: os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "2"   # what "auto" does on a full card: two layers without checkpointing, the others with
for k_, v_ in {"noattn": ("UNSLOTH_DSV41_SPARSE_ATTN", "0"), "nowin": ("UNSLOTH_DSV41_SPARSE_ATTN_WINDOW", "0"), "noidx": ("UNSLOTH_DSV41_INDEXER_FUSED", "0"), "notie": ("UNSLOTH_DSV41_TIE_KERNEL", "0"), "nomoe": ("UNSLOTH_MOE_BACKEND", "native_torch"), "ownmoe": ("UNSLOTH_DSV41_MOE_BACKEND", "0"), "nocomp": ("UNSLOTH_COMPILE_DISABLE", "1"), "det": ("UNSLOTH_X", "1")}.items():
    if k_ in OPT_: os.environ.__setitem__(v_[0], v_[1])
if "gc" in OPT_: os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "0"
if os.environ.get("FST_DBG"): import builtins, transformers; builtins._fst_dbg()
import unsloth, unsloth_zoo; from unsloth import FastModel as F; import torch, transformers, trl
kind, d, fmt, tag = sys.argv[1:5]; kind, *OPT = kind.split("-"); RAM = "ram" in OPT; card = torch.cuda.is_available() and not CPU; sync = torch.cuda.synchronize if card else (lambda: None); R = dict(tag = tag, versions = [unsloth.__version__, unsloth_zoo.__version__, transformers.__version__, trl.__version__, torch.__version__]); PHASE = ["load"]
L = int(os.environ.get("LEN", 512)); N = int(os.environ.get("STEPS", 12 if kind == "sft" else 8)); GiB = 2**30
import warnings, logging, io
from datasets import Dataset
KW = {"nf4": dict(load_in_4bit = True), "4bit": dict(load_in_4bit = True), "bf16": dict(load_in_4bit = False, dtype = torch.bfloat16), "int8": dict(load_in_4bit = False, load_in_8bit = "int8"), "bnb8": dict(load_in_4bit = False, load_in_8bit = "bnb"), "fp8": dict(load_in_4bit = False, load_in_fp8 = True), "nvfp4": dict(load_in_4bit = False), "fp8c": dict(load_in_4bit = False), "mxfp4": dict(load_in_4bit = False), "gguf": dict(gguf_file = "m.gguf", gguf_packed = True, load_in_4bit = False)}[fmt]
if CPU:
    import unsloth.models.llama as um; um.get_current_device = lambda: "cpu"; KW.update(device_map = {"": "cpu"}); import peft.peft_model as pm, peft.utils.save_and_load as ps; pm.infer_device = ps.infer_device = lambda: "cpu"; KW.update(dtype = torch.bfloat16 if os.environ.get("FST_BF16") else torch.float32) if fmt != "gguf" else None
if "map" in OPT: KW.update(device_map = "auto", max_memory = {0: "4GiB", "cpu": "40GiB"})
if "f16" in OPT: KW.update(dtype = torch.float16)
if "f32" in OPT: KW.update(dtype = torch.float32)
def finish(**k):
    R.update(k); R["total_s"] = round(time.time() - T0, 1); print("\nCELL", json.dumps(R), flush = True); os._exit(0 if R.get("ok") else 1)
def mib(x): return round(x / 2**20)
def dig2(m, L, V, KW, d, F, card):   # no training: does a loaded model give the same answer at every call? DIG lines
    from peft.tuners.tuners_utils import BaseTunerLayer
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n and p.requires_grad: p.normal_(0, 0.01, generator = torch.Generator(p.device).manual_seed(5))
    F.for_inference(m); g = torch.Generator().manual_seed(7); top = lambda a, b: round(float((a.float() - b.float()).abs().max()), 5)
    def P(*a): print("DIG", *a, flush = True)
    def call(ids, record = None, off = False, eager = False, order = None):
        hs = []
        if record is not None:
            def hook(n):
                def f(_, i, o):
                    for j, t in enumerate(o if isinstance(o, (tuple, list)) else [o]):
                        if isinstance(t, torch.Tensor): k = f"{n}#{j}"; record[k] = t.detach().float().cpu() if k not in record else record[k]; order.append(k) if k not in order else None
                return f
            hs = [x.register_forward_hook(hook(n)) for n, x in m.named_modules() if n]
        if eager: torch.compiler.set_stance("force_eager")
        try:
            with torch.no_grad(), (m.disable_adapter() if off else __import__("contextlib").nullcontext()): return m(input_ids = ids).logits.float().cpu()
        finally:
            torch.compiler.set_stance("default"); [h.remove() for h in hs]
    for length in (32, 200, 33):
        ids = torch.randint(10, V, (1, length), generator = g).to("cuda" if card else "cpu"); ref = {}
        for name, kw in (("lora", {}), ("base", dict(off = True)), ("lora eager", dict(eager = True)), ("base eager", dict(off = True, eager = True))):
            out = [call(ids, **kw) for _ in range(6)]; ref[name] = out[-1]; P(length, name, "six calls against the first", [top(o, out[0]) for o in out], "positions", [int(((o - out[0]).abs().amax(-1) > 0.005).sum()) for o in out], "size", round(float(out[0].abs().max()), 3))
        P(length, "compiled against eager", top(ref["lora"], ref["lora eager"]), top(ref["base"], ref["base eager"])); mix = [call(ids, off = bool(i % 2)) for i in range(8)]; P(length, "in turns lora", [top(mix[i], ref["lora"]) for i in (0, 2, 4, 6)], "base", [top(mix[i], ref["base"]) for i in (1, 3, 5, 7)])
        for off in (False, True):
            runs = []
            for _ in range(6): rec, order = {}, []; z = call(ids, rec, off, True, order); runs.append((rec, order, z))
            for i, (rec, order, z) in enumerate(runs[1:], 1):
                bad = [(k, top(rec[k], runs[0][0][k])) for k in runs[0][1] if k in rec and rec[k].shape == runs[0][0][k].shape and not torch.equal(rec[k], runs[0][0][k])]; P(length, "off" if off else "on", "call", i, "logits", top(z, runs[0][2]), "first different", bad[:4], "of", len(bad))
    finish(ok = True)
def dig(m, look, base, text):   # why a saved LoRA answers differently after loading: DIG lines
    import glob, safetensors.torch as st; from peft import get_peft_model_state_dict
    top = lambda a, b: round(float((a.float() - b.float()).abs().max()), 5)
    def P(*a): print("DIG", *a, flush = True)
    def eager(f, x):
        torch.compiler.set_stance("force_eager")
        try: return f(x)
        finally: torch.compiler.set_stance("default")
    def walk(x):   # output of each decoder layer
        out, hs = {}, []
        for n, l in x.named_modules():
            if type(l).__name__.endswith("DecoderLayer"): hs.append(l.register_forward_hook(lambda _, i, o, n = n: out.__setitem__(n, (o[0] if isinstance(o, tuple) else o).detach().float().cpu())))
        r = eager(look, x); [h.remove() for h in hs]; return out, r
    logs = dict(first = look(m)); logs.update(second = look(m), eager = eager(look, m), eager2 = eager(look, m), base = base(m), base_eager = eager(base, m)); P("in memory, against the first answer:", {k: top(v, logs["first"]) for k, v in logs.items() if "base" not in k}, "base compiled against eager", top(logs["base"], logs["base_eager"]), "adapter moves the logits by", top(logs["first"], logs["base"]))
    m.save_pretrained("dig"); text.save_pretrained("dig"); F_ = {}; [F_.update(st.load_file(f)) for f in glob.glob("dig/*.safetensors")]; live = {k: v for k, v in get_peft_model_state_dict(m).items()}
    P("file", len(F_), "tensors", sorted({str(v.dtype) for v in F_.values()}), "memory", len(live), "only file", sorted(set(F_) - set(live))[:6], "only memory", sorted(set(live) - set(F_))[:6]); d = {k: top(F_[k], live[k].cpu()) for k in set(F_) & set(live) if F_[k].shape == live[k].shape}; P("file against memory: not equal", {k: v for k, v in sorted(d.items()) if v}, "other shape", [(k, tuple(F_[k].shape), tuple(live[k].shape)) for k in set(F_) & set(live) if F_[k].shape != live[k].shape][:6])
    P("config", {k: v for k, v in json.load(open("dig/adapter_config.json")).items() if k in ("r", "lora_alpha", "target_modules", "target_parameters", "rank_pattern", "alpha_pattern", "use_rslora", "modules_to_save", "exclude_modules")})
    m2, _ = F.from_pretrained("dig", max_seq_length = L, **KW)
    own = lambda x: {**{k: v for k, v in x.named_parameters()}, **{k: v for k, v in x.named_buffers()}}
    def compare(when, m2):
        A, B = own(m), own(m2); P(when, "tensors", len(A), len(B), "only trained", sorted(set(A) - set(B))[:8], "only loaded", sorted(set(B) - set(A))[:8]); bad = []
        for k in sorted(set(A) & set(B)):
            a, b = A[k].data, B[k].data
            if a.dtype != b.dtype or a.shape != b.shape: bad.append((k, str(a.dtype), str(b.dtype), tuple(a.shape), tuple(b.shape)))
            elif not torch.equal(a.cpu(), b.cpu()): bad.append((k, str(a.dtype), top(a.cpu(), b.cpu()), "of", round(float(a.float().abs().max()), 5)))
            qa, qb = getattr(A[k], "quant_state", None), getattr(B[k], "quant_state", None)
            if (qa is None) != (qb is None): bad.append((k, "quant_state", qa is None, qb is None))
            elif qa is not None and not torch.equal(qa.absmax.cpu(), qb.absmax.cpu()): bad.append((k, "absmax", top(qa.absmax.cpu(), qb.absmax.cpu())))
        P(when, "different:", len(bad), bad[:14])
    compare("before the first answer", m2)
    sc = lambda x: {n: dict(l.scaling) for n, l in x.named_modules() if hasattr(l, "scaling") and isinstance(l.scaling, dict)}; sa, sb = sc(m), sc(m2); P("scaling: layers", len(sa), len(sb), "different", [(k, sa.get(k), sb.get(k)) for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)][:6])
    v = look(m2); P("loaded, against trained:", dict(compiled = top(v, logs["first"]), twice = top(look(m2), v), eager = top(eager(look, m2), logs["eager"]), base = top(base(m2), logs["base"]), base_eager = top(eager(base, m2), logs["base_eager"]))); compare("after", m2)
    (a, _), (b, _) = walk(m), walk(m2); P("layer outputs", {k.split("layers.")[-1]: (top(a[k], b[k]), round(float(a[k].abs().max()), 3)) for k in a if k in b})
    kinds = lambda x: {n: (type(l).__name__, type(getattr(l, "forward", None)).__name__, getattr(getattr(l, "forward", None), "__qualname__", "")) for n, l in x.named_modules()}; ka, kb = kinds(m), kinds(m2); P("modules different", [(k, ka.get(k), kb.get(k)) for k in sorted(set(ka) | set(kb)) if ka.get(k) != kb.get(k)][:8])
    del m2; import gc; gc.collect(); torch.cuda.empty_cache()
def main():
    if RAM:
        cap = float(os.environ.get("CARD_GIB", 0)) or round(0.55 * sum(os.stat(os.path.join(d, f)).st_blocks * 512 for f in os.listdir(d) if f.endswith((".gguf", ".safetensors"))) / GiB + 2.2, 1); R["cap_gib"] = cap; KW["offload_layers"] = "auto"
        if card: torch.cuda.set_per_process_memory_fraction(min(1.0, cap * GiB / torch.cuda.get_device_properties(0).total_memory))
    t = time.perf_counter(); m, tok = F.from_pretrained(d, max_seq_length = L, **KW); sync(); R["load_s"] = round(time.perf_counter() - t, 1); R["load_mib"] = mib(torch.cuda.memory_allocated()) if card else 0
    R["kind"] = f"{type(m).__name__} " + ",".join(sorted({type(x).__name__ for x in m.modules() if "inear" in type(x).__name__})[:4]) + " " + ",".join(sorted({str(p.dtype)[6:] for p in m.parameters()})); PHASE[0] = "lora"
    if kind == "dig4": sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe4; probe4.run(m, F, d, KW, L, finish, card, min(8000, m.get_input_embeddings().weight.shape[0]))
    if kind == "dig3": sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe; probe.run(m, F, d, KW, L, finish, card, min(8000, m.get_input_embeddings().weight.shape[0]))
    text = getattr(tok, "tokenizer", tok); R["words"] = len(text("x10 x11")["input_ids"])
    if R["words"] < 2:   # Transformers builds the class of the model type and drops the word list of this kit
        import tokenizers; text._tokenizer = tokenizers.Tokenizer.from_file(os.path.join(d, "tokenizer.json")); assert len(text("x10 x11")["input_ids"]) >= 2, type(text)
    g = torch.Generator().manual_seed(3); V = min(30000, len(text)); m = F.get_peft_model(m, r = 16, lora_alpha = 16, finetune_vision_layers = False, use_gradient_checkpointing = "unsloth", random_state = 3407)
    if RAM: lay = next(l for l in m.modules() if isinstance(l, torch.nn.ModuleList) and len(l) == getattr(m.config, "text_config", m.config).num_hidden_layers); sw = getattr(lay, "_unsloth_block_swap", None); R["swapped"] = 0 if sw is None else len(sw.indices)
    R["trainable"] = sum(p.numel() for p in m.parameters() if p.requires_grad); words = lambda k: " ".join(f"x{int(i)}" for i in torch.randint(10, V, (k,), generator = g)); common = dict(output_dir = "o", max_steps = N, logging_steps = 1, report_to = "none", save_strategy = "no", seed = 3407, learning_rate = 1e-3 if kind != "grpo" else 1e-4, warmup_steps = 0, gradient_accumulation_steps = 4 if RAM and kind == "sft" else 1, optim = "adamw_8bit" if card else "adamw_torch")
    PHASE[0] = "trainer"; common.update(use_cpu = True) if CPU else None
    if kind == "dig5": sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe5; probe5.run(m, F, L, finish, card, V)
    if kind == "dig2": dig2(m, L, V, KW, d, F, card)
    if kind == "sft":
        from trl import SFTConfig, SFTTrainer
        two = [torch.randint(10, V, (L,), generator = g).tolist() for _ in range(2)]   # the same two rows in every step: the loss has to fall
        tr = SFTTrainer(model = m, processing_class = text, train_dataset = Dataset.from_list([dict(input_ids = r) for _ in range(N * (4 if RAM else 1)) for r in two]), args = SFTConfig(per_device_train_batch_size = 2, dataset_kwargs = dict(skip_prepare_dataset = True), max_length = L, remove_unused_columns = False, **common))
    elif kind == "dpo":
        from trl import DPOConfig, DPOTrainer
        rows = [dict(prompt = words(40), chosen = " " + words(60), rejected = " " + words(60)) for _ in range(2)] * N
        tr = DPOTrainer(model = m, ref_model = None, processing_class = text, train_dataset = Dataset.from_list(rows), args = DPOConfig(per_device_train_batch_size = 2, max_length = L, **common))
    else:
        from trl import GRPOConfig, GRPOTrainer
        def reward(completions, completion_ids, **k): R.setdefault("lengths", []).append([len(x) for x in completion_ids][:4]); return [float(sum(x) % 7) for x in completion_ids]
        tr = GRPOTrainer(model = m, processing_class = text, reward_funcs = [reward], train_dataset = Dataset.from_list([dict(prompt = [dict(role = "user", content = words(60))]) for _ in range(4 * N)]), args = GRPOConfig(per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 48, temperature = 1.0, **common))
    S, P = R.setdefault("step_s", []), R.setdefault("peak_mib", [])
    class Clock(transformers.TrainerCallback):   # from outside: a wrapped training_step would switch off layer-by-layer accumulation
        def on_step_begin(self, *a, **k):
            PHASE[0] = f"step {len(S) + 1}"; sync(); self.t = time.perf_counter()
            if card: torch.cuda.reset_peak_memory_stats()
        def on_step_end(self, *a, **k):
            sync(); S.append(round(time.perf_counter() - self.t, 4)); P.append(mib(torch.cuda.max_memory_allocated()) if card else 0); R.setdefault("graphs_by_step", []).append(torch._dynamo.utils.counters["stats"].get("unique_graphs", 0))
            p = [x.__dict__["_unsloth_auto_skip"] for x in m.modules() if "_unsloth_auto_skip" in x.__dict__]; R["kept"] = [len(getattr(p[0], "kept", None) or ()), getattr(p[0], "planned", None)] if p else None   # layers without checkpointing
    tr.add_callback(Clock()); t = time.perf_counter(); tr.train(); sync(); R["train_s"] = round(time.perf_counter() - t, 1)
    if RAM:
        from unsloth.models import _decode_promote as dp; sw = dp._live_swap(m); R["in_ram"] = 0 if sw is None else len(sw.indices)
        try:
            from unsloth_zoo.block_swap_layer_major import layer_major_stats; R["layer_major"] = layer_major_stats().get("windows")
        except Exception as e: R["layer_major"] = type(e).__name__
    h = [x for x in tr.state.log_history if "loss" in x]; R["loss"] = [round(x["loss"], 5) for x in h]; R["norm"] = [round(float(x["grad_norm"]), 4) for x in h if x.get("grad_norm") is not None]
    late = sorted(S[4:]) or sorted(S); R["settled_ms"] = round(1000 * late[len(late) // 2], 1); R["settled_low_ms"] = round(1000 * late[0], 1); R["peak_later"] = max(P[4:] or P); C = torch._dynamo.utils.counters; R["graphs"] = C["stats"].get("unique_graphs", 0); R["finite"] = all(math.isfinite(x) for x in R["loss"] + R["norm"])
    lay = [x for x in m.modules() if type(x).__name__.endswith("DecoderLayer")]; R["frames"] = C["frames"].get("ok", 0); R["layer_kinds"] = len({(type(x).__name__, getattr(x, "layer_type", None) or getattr(getattr(x, "self_attn", None), "layer_type", None), type(getattr(x, "mlp", None)).__name__) for x in lay}); R["checkpointed"] = [i for i, x in enumerate(lay) if getattr(x, "gradient_checkpointing", False)]; R["layers"] = len(lay)
    try: from unsloth_zoo.temporary_patches.moe_utils import select_moe_backend; R["moe"] = select_moe_backend()
    except Exception as e: R["moe"] = type(e).__name__
    try:
        from unsloth.models import _block_compile as bc; R["blocks"] = str(bc.get_block_compile_stats())[:200]
    except Exception as e: R["blocks"] = type(e).__name__
    R["trees"] = [unsloth.__file__[-60:], unsloth_zoo.__file__[-60:]]
    if "ns" in OPT: finish(ok = True)   # no save
    if kind == "sft":
        PHASE[0] = "save"; ids = torch.randint(10, V, (1, 32), generator = g).to("cuda" if card else "cpu")
        def look(x):
            F.for_inference(x)
            with torch.no_grad(): return x(input_ids = ids).logits.float().cpu()
        def base(x):
            with x.disable_adapter(): return look(x)
        w = look(m); R["same_twice"] = round(float((look(m) - w).abs().max()), 4); w0 = base(m); dig(m, look, base, text) if "dig" in OPT else None; m.save_pretrained("lora"); text.save_pretrained("lora"); del tr, m; import gc; gc.collect(); torch.cuda.empty_cache() if card else None
        PHASE[0] = "load again"; m2, _ = F.from_pretrained("lora", max_seq_length = L, **({} if fmt == "gguf" else KW)); v = look(m2); R["again"] = round(float((v - w).abs().max()), 4); R["again_base"] = round(float((base(m2) - w0).abs().max()), 4); R["size"] = round(float(w.abs().max()), 3); R["again_top"] = round(float((v.argmax(-1) == w.argmax(-1)).float().mean()), 3)
    finish(ok = True)
try: main()
except BaseException as e:
    traceback.print_exc(); f = traceback.extract_tb(e.__traceback__); own = [x for x in f if "/unsloth" in x.filename] or f; finish(ok = False, phase = PHASE[0], error = f"{type(e).__name__}: {' '.join(str(e).split())[:300]}", at = f"{os.path.basename(own[-1].filename)}:{own[-1].lineno} {own[-1].name}", last = f"{os.path.basename(f[-1].filename)}:{f[-1].lineno}")
