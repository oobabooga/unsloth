"""One scenario in one process: python arm.py SCENARIO ARM OUT.json [k=v ...]. ARM: real | ours (stand-in, 8-bit layers) | auto (stand-in, load_in_8bit = True as shipped on Windows)."""
import json, os, sys, time, gc, traceback
scenario, arm, out = sys.argv[1:4]
opt = dict(kv.split("=", 1) for kv in sys.argv[4:])
if scenario == "diffusers":
    import subprocess; sys.exit(subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "diff.py"), arm, out, os.environ.get("WBN_CORE") or os.path.abspath("core")]).returncode)
# pkg = package, defaults; pkg8 = package, LLM.int8 kept; lin = stand-in as on Linux today; ours = stand-in with its LLM.int8 layers; ours8 = the same, LLM.int8 kept
for k in ("UNSLOTH_BNB_SHIM", "UNSLOTH_BNB_SHIM_INT8", "UNSLOTH_LOAD_IN_8BIT_AUTO"): os.environ.pop(k, None)
if arm in ("pkg", "pkg8"): os.environ["UNSLOTH_BNB_SHIM"] = "0"
else: os.environ["UNSLOTH_BNB_SHIM"] = "1"
if arm in ("ours", "ours8"): os.environ["UNSLOTH_BNB_SHIM_INT8"] = "1"
if arm in ("pkg8", "ours8"): os.environ["UNSLOTH_LOAD_IN_8BIT_AUTO"] = "0"
REAL = arm in ("pkg", "pkg8")
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
os.environ["WANDB_MODE"] = "disabled"; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
R = {"scenario": scenario, "arm": arm, "opt": opt}
T0 = time.time()
if opt.get("refuse") == "1":  # Windows refuses libtriton: only _triton_off.py is told it runs on Windows
    import importlib.machinery as MC, types
    class Refused:
        def create_module(self, spec): raise ImportError("DLL load failed while importing libtriton: An Application Control policy has blocked this file.", name = spec.name)
        def exec_module(self, module): pass
    _find = MC.PathFinder.find_spec.__func__
    MC.PathFinder.find_spec = classmethod(lambda cls, name, path = None, target = None: MC.ModuleSpec(name, Refused(), origin = "libtriton.pyd") if name == "triton._C.libtriton" else _find(cls, name, path, target))
    win = types.ModuleType("windows_sys"); win.__dict__.update({k: v for k, v in vars(sys).items() if not k.startswith("__")}); win.platform = "win32"
    _load = MC.SourceFileLoader.exec_module
    def _exec(self, module):
        _load(self, module)
        if module.__name__ == "unsloth._triton_off": module.sys = win
    MC.SourceFileLoader.exec_module = _exec
import unsloth
from unsloth import FastLanguageModel, FastModel
import torch, bitsandbytes as bnb, transformers, trl, peft
ROWS = {}
try:
    from bitsandbytes.autograd import _functions as FF
    if "rows" in opt and hasattr(FF, "_ONE_PASS_ROWS"): FF._ONE_PASS_ROWS = int(opt["rows"])
    if opt.get("tight") == "1": FF._room_to_keep = lambda W: False
    if opt.get("route") and hasattr(FF, "_compiled_route"): FF._compiled_route = torch._dynamo.assume_constant_result(lambda index: opt["route"].replace("_", " "))
    _k = getattr(FF, "_radeon_kernels", None)
    if hasattr(FF, "_packed_state"):
        _p = FF._packed_state
        def _seen(dtype, absmax, code, code2, absmax2, offset, N, K, *r): ROWS[f"{N}x{K}"] = ROWS.get(f"{N}x{K}", 0) + 1; return _p(dtype, absmax, code, code2, absmax2, offset, N, K, *r)
        FF._packed_state = _seen
except Exception as e: print("PATCH", e)
R["env"] = dict(torch = torch.__version__, transformers = transformers.__version__, trl = trl.__version__, peft = peft.__version__, bnb = bnb.__version__, gpu = torch.cuda.get_device_name(0), platform = sys.platform)
R["shim"] = bool(getattr(bnb, "__unsloth_shim__", False))
assert R["shim"] == (not REAL), "wrong arm"; R["bnb_file"] = bnb.__file__
R["unsloth"] = unsloth.__file__
if REAL:  # its own library has to be loaded and to work: a policy of the PC may refuse it, and then this arm says nothing
    try:
        from bitsandbytes.cextension import lib
        R["native"] = [type(lib).__name__, str(getattr(getattr(lib, "_lib", None), "_name", "")), str(getattr(lib, "error_msg", ""))[:600]]
        assert "Mock" not in R["native"][0] and R["native"][1], "its library did not load"
        x = torch.randn(4096, device = "cuda"); q, st = bnb.functional.quantize_4bit(x, quant_type = "nf4"); y = bnb.functional.dequantize_4bit(q, st); assert float((y - x).norm() / x.norm()) < .2, "wrong numbers"
        R["native_ok"] = True
    except BaseException as e:
        R["VOID"] = f"the installed package cannot run here: {type(e).__name__}: {e}"[:900]; json.dump(R, open(out, "w"), indent = 1, default = str); print("RESULT VOID", json.dumps(R)[:1500], flush = True); sys.exit(3)
MODEL = opt.get("model", "unsloth/Qwen3-1.7B"); STEPS = int(opt.get("steps", 40)); SEED = int(opt.get("seed", 3407)); BS = int(opt.get("bs", 2)); LEN = int(opt.get("len", 512)); OPTIM = opt.get("optim", "adamw_8bit")
WORK = os.path.join(os.path.dirname(os.path.abspath(out)), "work", os.path.basename(out)[:-5]); os.makedirs(WORK, exist_ok = True)

def texts(n, skip = 0):
    own = os.path.join(os.path.dirname(os.path.abspath(__file__)), "texts.json")
    if os.path.isfile(own): return json.load(open(own))[str(skip)][:n]
    from datasets import load_dataset
    ds = load_dataset("yahma/alpaca-cleaned", split = f"train[{skip}:{skip + n}]")
    return [f"### Instruction:\n{r['instruction']}\n{r['input']}\n### Response:\n{r['output']}" for r in ds]

def lora(model, FM, **kw):
    return FM.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", use_gradient_checkpointing = opt.get("gc", "unsloth"), random_state = SEED,
        target_modules = opt.get("targets", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(","), **kw)

@torch.no_grad()
def evaluate(model, tok, n = 48):
    model.eval(); tot = cnt = 0
    for t in texts(n, 20000):
        ids = tok(t, return_tensors = "pt", truncation = True, max_length = LEN).input_ids.cuda()
        l = model(input_ids = ids, labels = ids).loss
        k = ids.shape[1] - 1; tot += float(l) * k; cnt += k
    model.train(); return tot / cnt

def layer_kinds(model):
    from collections import Counter
    return dict(Counter(type(m).__module__.split(".")[0] + "." + type(m).__name__ for m in model.modules() if "inear" in type(m).__name__))

def train(model, tok, steps, resume = None, save_at = None, name = "run"):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    times = []
    class CB(transformers.TrainerCallback):
        def on_step_begin(self, *a, **k):
            if opt.get("prof") == "1" and len(times) == 5: torch.cuda.memory._record_memory_history(max_entries = 400000, stacks = "python"); self.mark = torch.cuda.memory_allocated()
            if opt.get("prof") == "1" and len(times) == 7: self.p = torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], with_stack = False); self.p.__enter__()
            torch.cuda.synchronize(); self.t = time.time()
        def on_step_end(self, *a, **k):
            torch.cuda.synchronize(); times.append(time.time() - self.t)
            if opt.get("prof") == "1" and len(times) == 6: snap = torch.cuda.memory._snapshot(); torch.cuda.memory._record_memory_history(enabled = None); R["mem"] = peak_of(snap, self.mark)
            if opt.get("prof") == "1" and len(times) == 8: self.p.__exit__(None, None, None); R["ops"] = [(e.key[:90], round(e.self_device_time_total / 1e3, 2), e.count) for e in sorted(self.p.key_averages(), key = lambda e: -e.self_device_time_total)[:40]]
    CB.__module__ = "transformers.lnb"
    cfg = SFTConfig(output_dir = f"{WORK}/{name}", per_device_train_batch_size = BS, max_steps = steps, learning_rate = 2e-4, lr_scheduler_type = "constant", warmup_steps = 0, logging_steps = 1, optim = OPTIM,
        seed = SEED, report_to = "none", save_strategy = "steps" if save_at else "no", save_steps = save_at or 500, dataset_text_field = "text", max_length = LEN, dataset_num_proc = 1, weight_decay = 0.01,
        fp16 = not torch.cuda.is_bf16_supported(including_emulation = False), bf16 = torch.cuda.is_bf16_supported(including_emulation = False))
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_dict({"text": texts(BS * steps + 8)}), args = cfg, callbacks = [CB()])
    torch.cuda.reset_peak_memory_stats()
    tr.train(resume_from_checkpoint = resume)
    losses = [h["loss"] for h in tr.state.log_history if "loss" in h]
    s = sorted(times[5:] or times)
    return dict(losses = losses, sec_per_step = s[len(s) // 2], first_step = times[0], peak_gb = torch.cuda.max_memory_allocated() / 2**30, optimizer = type(getattr(tr.optimizer, "optimizer", tr.optimizer)).__module__ + "." + type(getattr(tr.optimizer, "optimizer", tr.optimizer)).__name__)

def peak_of(snap, start):  # what was allocated since the step began and still lived at its peak, by the lines that allocated it
    live, cur, best, at = {}, 0, 0, {}
    for e in snap["device_traces"][0]:
        if e["action"] == "alloc": live[e["addr"]] = e; cur += e["size"]
        elif e["action"] in ("free_completed", "free") and e["addr"] in live: cur -= live.pop(e["addr"])["size"]
        if cur > best: best, at = cur, dict(live)
    from collections import Counter
    c, n = Counter(), Counter()
    for e in at.values():
        f = [f"{x['filename'].replace(chr(92), '/').split('site-packages/')[-1].split('states/')[-1]}:{x['line']} {x['name']}" for x in e["frames"] if x["filename"].endswith(".py")]
        k = " < ".join([x for x in f if "torch/" not in x[:8]][:5]) or " < ".join(f[:4]); c[k] += e["size"]; n[k] += 1
    return dict(step_start_gb = start / 2**30, step_peak_gb = best / 2**30, at_peak = [(k, round(v / 2**20, 1), n[k]) for k, v in c.most_common(14)])

def load(FM = FastLanguageModel, name = None, **kw):
    t = time.time(); torch.cuda.reset_peak_memory_stats()
    m, tok = FM.from_pretrained(name or MODEL, max_seq_length = LEN, **kw)
    R.setdefault("loads", []).append(dict(sec = time.time() - t, alloc_gb = torch.cuda.memory_allocated() / 2**30, peak_gb = torch.cuda.max_memory_allocated() / 2**30, kinds = layer_kinds(m)))
    return m, tok

@torch.no_grad()
def logits(model, tok):
    model.eval()
    ids = tok("The capital of France is Paris, and the capital of Germany is", return_tensors = "pt").input_ids.cuda()
    return model(input_ids = ids).logits.float().cpu()

def rel(a, b): return float((a - b).norm() / b.norm())

def free(*_):
    gc.collect(); torch.cuda.empty_cache()

def run():
    bits = {"8": dict(load_in_8bit = True, load_in_4bit = False), "16": dict(load_in_4bit = False)}.get(opt.get("bits", "4"), dict(load_in_4bit = True))
    if scenario == "sft":
        m, tok = load(**bits); base = logits(m, tok); torch.save(base, out + ".logits.pt")
        m = lora(m, FastLanguageModel); R["eval_before"] = evaluate(m, tok)
        R["train"] = train(m, tok, STEPS); R["eval_after"] = evaluate(m, tok); R["kinds_after"] = layer_kinds(m)
        FastLanguageModel.for_inference(m)
        ids = tok("### Instruction:\nName three primary colours.\n\n### Response:\n", return_tensors = "pt").to("cuda"); t = time.time()
        g = m.generate(**ids, max_new_tokens = 48, do_sample = False); R["gen_sec"] = time.time() - t; R["gen"] = tok.decode(g[0][ids.input_ids.shape[1]:])
        tuned = logits(m, tok)
        if opt.get("save", "1") == "1":
            m.save_pretrained(f"{WORK}/lora"); tok.save_pretrained(f"{WORK}/lora")
            m.save_pretrained_merged(f"{WORK}/merged", tok, save_method = "merged_16bit")
            if opt.get("gguf"): 
                t = time.time(); m.save_pretrained_gguf(f"{WORK}/gguf", tok, quantization_method = opt["gguf"]); R["gguf"] = dict(sec = time.time() - t, files = [f for d, _, fs in os.walk(WORK) for f in fs if f.endswith(".gguf")])
            del m; free()
            r, rt = load(name = f"{WORK}/lora", **bits); R["reload_lora_rel"] = rel(logits(r, rt), tuned); del r; free()
            r, rt = load(name = f"{WORK}/merged", load_in_4bit = False); R["merged_rel"] = rel(logits(r, rt), tuned); R["merged_eval"] = evaluate(r, rt)
    elif scenario == "ckpt8":   # LLM.int8 checkpoint: write; read the other arm's
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(MODEL)
        m = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config = BitsAndBytesConfig(load_in_8bit = True), device_map = {"": 0}, dtype = torch.float16)
        sd = m.state_dict(); R["codes_sum"] = int(sum(v.long().sum() for v in sd.values() if v.dtype == torch.int8)); R["scb_sum"] = float(sum(v.double().sum() for k, v in sd.items() if k.endswith("SCB")))
        import hashlib; h = hashlib.sha256(); [h.update(v.cpu().numpy().tobytes()) for k, v in sorted(sd.items()) if v.dtype == torch.int8 or k.endswith("SCB")]; R["sha"] = h.hexdigest()
        own = logits(m, tok); path = f"{WORK}/int8"; m.save_pretrained(path); tok.save_pretrained(path); del m; free()
        r, rt = load(name = path, load_in_4bit = False); R["reload_kinds"] = R["loads"][-1]["kinds"]; R["reload_rel"] = rel(logits(r, rt), own)
        r = lora(r, FastLanguageModel); R["eval_before"] = evaluate(r, rt); R["train"] = train(r, rt, 6); r.save_pretrained_merged(f"{WORK}/merged", rt, save_method = "merged_16bit"); R["merged_files"] = sorted(os.listdir(f"{WORK}/merged"))[:12]
        if opt.get("other") and os.path.isdir(opt["other"]):
            del r; free(); r, rt = load(name = opt["other"], load_in_4bit = False); R["other_rel"] = rel(logits(r, rt), own)
    elif scenario == "int8err":  # distance of 8-bit loads from the 16-bit model: LLM.int8 with / without its outlier rule, ours
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        import torch.nn.functional as TF
        tok = AutoTokenizer.from_pretrained(MODEL); bf = torch.cuda.is_bf16_supported(including_emulation = False); dt = torch.bfloat16 if bf else torch.float16
        ts = [tok(t, return_tensors = "pt", truncation = True, max_length = LEN).input_ids.cuda() for t in texts(48, 20000)]
        @torch.no_grad()
        def outs(m):
            m.eval(); return [m(input_ids = i).logits[0].float().cpu() for i in ts]
        def loss(ls): return sum(float(TF.cross_entropy(l[:-1], i[0, 1:].cpu(), reduction = "sum")) for l, i in zip(ls, ts)) / sum(i.shape[1] - 1 for i in ts)
        m = AutoModelForCausalLM.from_pretrained(MODEL, dtype = dt, device_map = {"": 0}); ref = outs(m); R["loss16"] = loss(ref); del m; free()
        for thr in ((6.0, 0.0) if REAL else (6.0,)):
            m = AutoModelForCausalLM.from_pretrained(MODEL, dtype = dt, device_map = {"": 0}, quantization_config = BitsAndBytesConfig(load_in_8bit = True, llm_int8_threshold = thr)); t = time.time(); o = outs(m); sec = time.time() - t
            kl = sum(float(TF.kl_div(a.log_softmax(-1), b.log_softmax(-1), log_target = True, reduction = "sum")) for a, b in zip(o, ref)) / sum(i.shape[1] for i in ts)
            R[f"thr{thr:g}"] = dict(loss = loss(o), logits_rel = float(sum((a - b).norm() ** 2 for a, b in zip(o, ref)) ** .5 / sum(b.norm() ** 2 for b in ref) ** .5), kl = kl, top1 = float(sum((a.argmax(-1) == b.argmax(-1)).sum() for a, b in zip(o, ref)) / sum(i.shape[1] for i in ts)), eval_sec = sec); del m; free()
    elif scenario == "gen":  # tokens per second with 1, 4 and 8 prompts, and the first token of a longer prompt
        m, tok = load(**bits); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
        if opt.get("lora") == "1": m = lora(m, FastLanguageModel)
        FastLanguageModel.for_inference(m); P = [f"### Instruction:\nWrite a long story about {w}.\n\n### Response:\n" for w in ("a red fox", "the sea at night", "two brothers who repair a very old clock", "rain", "a small town", "winter", "the last train home", "a gardener")]
        R["gen"] = {}
        def one(ids, n):
            torch.cuda.synchronize(); t = time.time(); g = m.generate(**ids, max_new_tokens = n, min_new_tokens = n, do_sample = False); torch.cuda.synchronize(); return time.time() - t, g[:, ids.input_ids.shape[1]:].tolist()
        for n in (1, 4, 8):
            ids = tok(P[:n], return_tensors = "pt", padding = True).to("cuda"); one(ids, 64); r = [one(ids, 64) for _ in range(5)]; T = sorted(x[0] for x in r)
            R["gen"][n] = dict(sec = T[2], spread = T[-1] - T[0], tok_s = 64 * n / T[2], ids = r[0][1], repeat = r[0][1] == r[1][1])
        for rows in (100, 300, 500):
            ids = tok(P[0] + " word" * 600, return_tensors = "pt").to("cuda"); ids = type(ids)({k: v[:, :rows] for k, v in ids.items()}); one(ids, 1); T = sorted(one(ids, 1)[0] for _ in range(9)); R["gen"][f"first_{rows}"] = T[4]
        hip = sys.modules.get("unsloth.kernels.nf4_rows_hip"); R["hip_calls"] = hip and hip.STATS["calls"]; R["hip_failed"] = hip and [str(e)[:300] for e in hip._FAILED]; R["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    elif scenario == "optim":
        m, tok = load(load_in_4bit = True); m = lora(m, FastLanguageModel)
        R["train"] = train(m, tok, 12, resume = opt.get("resume") or None, save_at = 6, name = "opt")
    elif scenario == "vision":
        from unsloth import FastVisionModel
        from unsloth.trainer import UnslothVisionDataCollator
        from trl import SFTConfig, SFTTrainer
        from PIL import Image, ImageDraw
        m, tok = load(FastVisionModel, **bits); m = FastVisionModel.get_peft_model(m, r = 16, random_state = SEED); FastVisionModel.for_training(m)
        def row(i):
            im = Image.new("RGB", (224, 224), (i * 37 % 255, i * 91 % 255, i * 53 % 255)); ImageDraw.Draw(im).rectangle([40, 40, 40 + i * 9 % 150 + 8, 180], fill = (255, 255, 0))
            return {"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe the image."}, {"type": "image", "image": im}]}, {"role": "assistant", "content": [{"type": "text", "text": f"A yellow box {i} on a flat background."}]}]}
        times = []
        class CB(transformers.TrainerCallback):
            def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.time()
            def on_step_end(self, *a, **k):
                torch.cuda.synchronize(); times.append(time.time() - self.t)
                if opt.get("vprof") == "1" and len(times) == 20: self.p = torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CUDA]); self.p.__enter__()
                if opt.get("vprof") == "1" and len(times) == 21: self.p.__exit__(None, None, None); R["ops"] = [(e.key[:110], round(e.self_device_time_total / 1e3, 2), e.count) for e in sorted(self.p.key_averages(), key = lambda e: -e.self_device_time_total)[:45]]; R["gpu_ms"] = round(sum(e.self_device_time_total for e in self.p.key_averages()) / 1e3, 1)
        CB.__module__ = "transformers.lnb"; bf = torch.cuda.is_bf16_supported(including_emulation = False)
        tr = SFTTrainer(model = m, processing_class = tok, data_collator = UnslothVisionDataCollator(m, tok), train_dataset = [row(i) for i in range(BS * 24)], callbacks = [CB()], args = SFTConfig(output_dir = WORK, per_device_train_batch_size = BS, max_steps = int(opt.get("vsteps", 12)), learning_rate = 2e-4, lr_scheduler_type = "constant", logging_steps = 1, optim = "adamw_8bit", seed = SEED, report_to = "none", fp16 = not bf, bf16 = bf, remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = {"skip_prepare_dataset": True}, max_length = 1024))
        torch.cuda.reset_peak_memory_stats(); tr.train(); R["times"] = list(times); times = sorted(times[3:19])
        R["train"] = dict(losses = [h["loss"] for h in tr.state.log_history if "loss" in h], sec_per_step = times[len(times) // 2], peak_gb = torch.cuda.max_memory_allocated() / 2**30)
    elif scenario == "grpo":
        from datasets import Dataset
        from trl import GRPOConfig, GRPOTrainer
        m, tok = load(**bits); m = lora(m, FastLanguageModel); times = []
        class CB(transformers.TrainerCallback):
            def on_step_begin(self, *a, **k): torch.cuda.synchronize(); self.t = time.time()
            def on_step_end(self, *a, **k): torch.cuda.synchronize(); times.append(time.time() - self.t)
        CB.__module__ = "transformers.lnb"
        def reward(completions, **k): return [-abs(len(set(str(c).split())) - 40) / 40 for c in completions]
        bf = torch.cuda.is_bf16_supported(including_emulation = False)
        tr = GRPOTrainer(model = m, processing_class = tok, reward_funcs = [reward], callbacks = [CB()], train_dataset = Dataset.from_dict({"prompt": [f"### Instruction:\nWrite a short text about the number {i}.\n\n### Response:\n" for i in range(64)]}),
            args = GRPOConfig(**({"max_prompt_length": 64} if "max_prompt_length" in __import__("inspect").signature(GRPOConfig.__init__).parameters else {}), output_dir = WORK, per_device_train_batch_size = 4, num_generations = 4, max_completion_length = 128, max_steps = int(opt.get("steps", 12)), learning_rate = 1e-5, logging_steps = 1, optim = "adamw_8bit", seed = SEED, report_to = "none", save_strategy = "no", fp16 = not bf, bf16 = bf, temperature = 1.0))
        torch.cuda.reset_peak_memory_stats(); tr.train(); s = sorted(times[2:])
        R["train"] = dict(losses = [h["loss"] for h in tr.state.log_history if "loss" in h], rewards = [h.get("reward") for h in tr.state.log_history if "loss" in h], sec_per_step = s[len(s) // 2], peak_gb = torch.cuda.max_memory_allocated() / 2**30)
    elif scenario == "embed":
        from unsloth import FastSentenceTransformer
        import torch.nn.functional as TF
        m = FastSentenceTransformer.from_pretrained(MODEL, max_seq_length = 256, load_in_16bit = False, **bits)
        m = FastSentenceTransformer.get_peft_model(m, r = 16, target_modules = opt["targets"].split(","), random_state = SEED, task_type = "FEATURE_EXTRACTION")
        R["kinds"] = layer_kinds(m); t = texts(16); ps = [p for p in m.parameters() if p.requires_grad]; o = bnb.optim.AdamW8bit(ps, lr = 1e-4); L = []
        for i in range(10):
            with torch.autocast("cuda", dtype = torch.float16 if not torch.cuda.is_bf16_supported(including_emulation = False) else torch.bfloat16):
                e = m({k: v.cuda() for k, v in m.tokenize(t).items() if hasattr(v, "cuda")})["sentence_embedding"].float()
                e = TF.normalize(e, dim = -1); l = TF.cross_entropy(e @ e.roll(1, 0).T * 20, torch.arange(16).cuda())
            l.backward(); o.step(); o.zero_grad(); L.append(l.item())
        R["train"] = dict(losses = L, peak_gb = torch.cuda.max_memory_allocated() / 2**30)
    else: raise SystemExit("unknown scenario")

try:
    run(); R["ok"] = True
    try:
        from bitsandbytes.autograd import _functions as FF; H = (getattr(FF, "_RADEON", None) or [None])[0]; R["hip_calls"] = H.STATS["calls"] if H else 0
    except Exception as e: R["mode"] = repr(e)
except BaseException as e:
    R["ok"] = False; R["error"] = f"{type(e).__name__}: {e}"[:1500]; R["tb"] = traceback.format_exc()[-3500:]
try:
    from unsloth.kernels.dequant_cache import STATS as DS; R["cache"] = dict(DS)
except Exception as e: R["cache"] = repr(e)
R["commits"] = {k: os.path.dirname(sys.modules[k].__file__) for k in ("unsloth", "unsloth_zoo") if k in sys.modules}
R["total_sec"] = time.time() - T0; R["packed"] = ROWS
try: R["route"] = FF._compiled_route(0)
except Exception as e: R["route"] = repr(e)[:80]
json.dump(R, open(out, "w"), indent = 1, default = str)
print("RESULT", json.dumps({k: v for k, v in R.items() if k not in ("tb", "loads", "env")}, default = str)[:1500], flush = True)
if not R["ok"]: print(R["tb"], flush = True); sys.exit(1)
