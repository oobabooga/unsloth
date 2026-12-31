# cell.py KIND DIR FMT TAG : one cell. KIND-ram: layers in the PC's memory, a card of CARD_GIB, accumulation 4; -mix / -gc: two layers / no layer without checkpointing; -tri: experts on the Triton kernels; -map: device_map "auto" with 4 GiB; -f16. KIND sft (12 steps, save, load again), grpo (8 steps of 4 answers) or dpo (8 steps); layers compiled as by default. Prints one line CELL {json}
import json, os, sys, time, math, traceback; T0 = time.time()
CPU = os.environ.get("FST_CPU") == "1"   # rehearsal of this script without a card
if CPU: sys.path[:0] = os.environ["FST_TESTS"].split(":"); import _zoo_aggressive_cuda_spoof as spoof; spoof.apply()
OPT_ = sys.argv[1].split("-")[1:]
if "tri" in OPT_: os.environ["UNSLOTH_MOE_BACKEND"] = "unsloth_triton"
if "mix" in OPT_: os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "2"   # what "auto" does on a full card: two layers without checkpointing, the others with
if "gc" in OPT_: os.environ["UNSLOTH_GC_KEEP_LAYERS"] = "0"
if os.environ.get("FST_DBG"): import builtins, transformers; builtins._fst_dbg()
import unsloth, unsloth_zoo; from unsloth import FastModel as F; import torch, transformers, trl
kind, d, fmt, tag = sys.argv[1:5]; kind, *OPT = kind.split("-"); RAM = "ram" in OPT; card = torch.cuda.is_available() and not CPU; sync = torch.cuda.synchronize if card else (lambda: None); R = dict(tag = tag, versions = [unsloth.__version__, unsloth_zoo.__version__, transformers.__version__, trl.__version__, torch.__version__]); PHASE = ["load"]
L = int(os.environ.get("LEN", 512)); N = int(os.environ.get("STEPS", 12 if kind == "sft" else 8)); GiB = 2**30
import warnings, logging, io
from datasets import Dataset
KW = {"nf4": dict(load_in_4bit = True), "4bit": dict(load_in_4bit = True), "bf16": dict(load_in_4bit = False, dtype = torch.bfloat16), "int8": dict(load_in_4bit = False, load_in_8bit = "int8"), "bnb8": dict(load_in_4bit = False, load_in_8bit = "bnb"), "fp8": dict(load_in_4bit = False, load_in_fp8 = True), "nvfp4": dict(load_in_4bit = False), "fp8c": dict(load_in_4bit = False), "mxfp4": dict(load_in_4bit = False), "gguf": dict(gguf_file = "m.gguf", gguf_packed = True, load_in_4bit = False)}[fmt]
if CPU:
    import unsloth.models.llama as um; um.get_current_device = lambda: "cpu"; KW.update(device_map = {"": "cpu"}); KW.update(dtype = torch.bfloat16 if os.environ.get("FST_BF16") else torch.float32) if fmt != "gguf" else None
if "map" in OPT: KW.update(device_map = "auto", max_memory = {0: "4GiB", "cpu": "40GiB"})
if "f16" in OPT: KW.update(dtype = torch.float16)
def finish(**k):
    R.update(k); R["total_s"] = round(time.time() - T0, 1); print("\nCELL", json.dumps(R), flush = True); os._exit(0 if R.get("ok") else 1)
def mib(x): return round(x / 2**20)
def main():
    if RAM:
        cap = float(os.environ.get("CARD_GIB", 0)) or round(0.55 * sum(os.stat(os.path.join(d, f)).st_blocks * 512 for f in os.listdir(d) if f.endswith((".gguf", ".safetensors"))) / GiB + 2.2, 1); R["cap_gib"] = cap; KW["offload_layers"] = "auto"
        if card: torch.cuda.set_per_process_memory_fraction(min(1.0, cap * GiB / torch.cuda.get_device_properties(0).total_memory))
    t = time.perf_counter(); m, tok = F.from_pretrained(d, max_seq_length = L, **KW); sync(); R["load_s"] = round(time.perf_counter() - t, 1); R["load_mib"] = mib(torch.cuda.memory_allocated()) if card else 0
    R["kind"] = f"{type(m).__name__} " + ",".join(sorted({type(x).__name__ for x in m.modules() if "inear" in type(x).__name__})[:4]) + " " + ",".join(sorted({str(p.dtype)[6:] for p in m.parameters()})); PHASE[0] = "lora"
    text = getattr(tok, "tokenizer", tok); R["words"] = len(text("x10 x11")["input_ids"])
    if R["words"] < 2:   # Transformers builds the class of the model type and drops the word list of this kit
        import tokenizers; text._tokenizer = tokenizers.Tokenizer.from_file(os.path.join(d, "tokenizer.json")); assert len(text("x10 x11")["input_ids"]) >= 2, type(text)
    g = torch.Generator().manual_seed(3); V = min(30000, len(text)); m = F.get_peft_model(m, r = 16, lora_alpha = 16, finetune_vision_layers = False, use_gradient_checkpointing = "unsloth", random_state = 3407)
    if RAM: lay = next(l for l in m.modules() if isinstance(l, torch.nn.ModuleList) and len(l) == getattr(m.config, "text_config", m.config).num_hidden_layers); sw = getattr(lay, "_unsloth_block_swap", None); R["swapped"] = 0 if sw is None else len(sw.indices)
    R["trainable"] = sum(p.numel() for p in m.parameters() if p.requires_grad); words = lambda k: " ".join(f"x{int(i)}" for i in torch.randint(10, V, (k,), generator = g)); common = dict(output_dir = "o", max_steps = N, logging_steps = 1, report_to = "none", save_strategy = "no", seed = 3407, learning_rate = 1e-3 if kind != "grpo" else 1e-4, warmup_steps = 0, gradient_accumulation_steps = 4 if RAM and kind == "sft" else 1, optim = "adamw_8bit" if card else "adamw_torch")
    PHASE[0] = "trainer"; common.update(use_cpu = True) if CPU else None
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
    if kind == "sft":
        PHASE[0] = "save"; ids = torch.randint(10, V, (1, 32), generator = g).to("cuda" if card else "cpu")
        def look(x):
            F.for_inference(x)
            with torch.no_grad(): return x(input_ids = ids).logits.float().cpu()
        def base(x):
            with x.disable_adapter(): return look(x)
        w = look(m); R["same_twice"] = round(float((look(m) - w).abs().max()), 4); w0 = base(m); m.save_pretrained("lora"); text.save_pretrained("lora"); del tr, m; import gc; gc.collect(); torch.cuda.empty_cache() if card else None
        PHASE[0] = "load again"; m2, _ = F.from_pretrained("lora", max_seq_length = L, **({} if fmt == "gguf" else KW)); v = look(m2); R["again"] = round(float((v - w).abs().max()), 4); R["again_base"] = round(float((base(m2) - w0).abs().max()), 4); R["size"] = round(float(w.abs().max()), 3); R["again_top"] = round(float((v.argmax(-1) == w.argmax(-1)).float().mean()), 3)
    finish(ok = True)
try: main()
except BaseException as e:
    traceback.print_exc(); f = traceback.extract_tb(e.__traceback__); own = [x for x in f if "/unsloth" in x.filename] or f; finish(ok = False, phase = PHASE[0], error = f"{type(e).__name__}: {' '.join(str(e).split())[:300]}", at = f"{os.path.basename(own[-1].filename)}:{own[-1].lineno} {own[-1].name}", last = f"{os.path.basename(f[-1].filename)}:{f[-1].lineno}")
