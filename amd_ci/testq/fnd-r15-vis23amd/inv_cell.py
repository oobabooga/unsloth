"""One cell of the release check of unsloth-zoo 2026.12.15, in one process (or under torchrun). argv: cell. Prints one line REL {json}."""
import gc, hashlib, json, os, statistics, sys, time, traceback
cell = sys.argv[1]; arm = os.environ["ARM"]; t00 = time.time(); RANK, LOCAL, WORLD = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("LOCAL_RANK", 0), ("WORLD_SIZE", 1)))
import unsloth
from unsloth import FastLanguageModel, FastModel, FastVisionModel
import torch, transformers, trl, peft, unsloth_zoo
from importlib.metadata import version
from datasets import Dataset
bf = torch.cuda.is_bf16_supported() and torch.version.hip is not None or torch.cuda.get_device_capability()[0] >= 8; ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
R = dict(arm = arm, cell = cell, tf = transformers.__version__, trl = trl.__version__, peft = peft.__version__, torch = torch.__version__, core = version("unsloth"), zoo = os.path.basename(os.path.dirname(os.path.dirname(unsloth_zoo.__file__))), card = torch.cuda.get_device_name())
def text(i, L = 512):
    n = L // 12; return f"List every integer from {i} through {i + n}, followed by its square and cube.", "\n".join(f"{j}  {j * j}  {j ** 3}" for j in range(i, i + n))
class Clock(transformers.TrainerCallback):
    def __init__(s): s.t, s.loss = [], []
    def on_step_end(s, a, st, c, **k): torch.cuda.synchronize(); s.t.append(time.perf_counter())
    def on_log(s, a, st, c, logs = None, **k):
        if logs and "loss" in logs: s.loss.append(round(float(logs["loss"]), 5))
Clock.__module__ = "transformers.trainer_callback"; ck = Clock()
def common(steps, bs, **k): return dict(output_dir = "o", per_device_train_batch_size = bs, max_steps = steps, warmup_steps = 2, learning_rate = 1e-4, logging_steps = 1, optim = "adamw_8bit" if torch.version.hip is None else "adamw_torch", seed = 3407, report_to = "none", save_strategy = "no", bf16 = bf, fp16 = not bf, **k)
def lora(F, m, **k): return F.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", use_gradient_checkpointing = "unsloth", random_state = 3407, **k)
def go(tr, skip):
    import dump
    dump.attach(tr, R)
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter(); tr.train(); d = [b - a for a, b in zip(ck.t, ck.t[1:])][skip:]
    R.update(ms = round(1e3 * statistics.median(d), 2), spread = [round(1e3 * sorted(d)[int(len(d) * q)], 2) for q in (.1, .9)], first_s = round(ck.t[0] - t0, 1), loss = ck.loss, peak = torch.cuda.max_memory_allocated() >> 20)
def chat(tok, rows): return [tok.apply_chat_template([dict(role = "user", content = q), dict(role = "assistant", content = a)], tokenize = False) for q, a in rows]
def load(F, repo, **k):
    if WORLD > 1: k["device_map"] = {"": LOCAL}
    t0 = time.perf_counter(); r = F.from_pretrained(repo, **k); torch.cuda.synchronize(); R.setdefault("load_s", round(time.perf_counter() - t0, 1)); return r
def sft(F, repo, steps, bs = 2, L = 512, **k):
    m, tok = load(F, repo, max_seq_length = 2048, load_in_4bit = True, use_exact_model_name = True); m = lora(F, m, target_modules = ALL)
    ds = Dataset.from_dict(dict(text = chat(tok, [text(10 * i, 2 * L) for i in range(steps * bs * WORLD + 4)])))
    tr = trl.SFTTrainer(model = m, processing_class = tok, train_dataset = ds, callbacks = [ck], args = trl.SFTConfig(dataset_text_field = "text", max_length = L, **common(steps, bs, **k))); go(tr, 6)
    if WORLD > 1:
        import torch.distributed as D
        R.update(wrapped = type(tr.model_wrapped).__name__, world = D.get_world_size()); s = sum(p.detach().double().pow(2).sum().item() for n, p in m.named_parameters() if "lora_B" in n); x = [None] * WORLD; D.all_gather_object(x, [round(s, 8), ck.loss[-1:]]); R["ranks"] = x
def greedy(m, tok, prompts, n):
    t = getattr(tok, "tokenizer", tok); t.padding_side = "left"; e = t(prompts, return_tensors = "pt", padding = True).to("cuda"); torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.inference_mode(): o = m.generate(**{k: v for k, v in e.items() if k in ("input_ids", "attention_mask")}, max_new_tokens = n, min_new_tokens = n, do_sample = False, use_cache = True)
    torch.cuda.synchronize(); return o[:, e["input_ids"].shape[1]:].tolist(), len(prompts) * n / (time.perf_counter() - t0)
def free(): gc.collect(); torch.cuda.empty_cache()
S = "unsloth/Qwen3-0.6B"
try:
    if cell == "sftq": sft(FastLanguageModel, "unsloth/Qwen3-0.6B-unsloth-bnb-4bit", int(os.environ.get("STEPS", "30")))
    elif cell == "sftl": sft(FastLanguageModel, "unsloth/Llama-3.2-1B-Instruct-unsloth-bnb-4bit", 30)
    elif cell == "load":
        from huggingface_hub import snapshot_download
        d = snapshot_download("unsloth/gemma-4-E4B-it-unsloth-bnb-4bit")   # read once before the clock: the disk is not the question
        for f in os.listdir(d):
            with open(os.path.join(d, f), "rb") as h:
                while h.read(1 << 26): pass
        torch.cuda.reset_peak_memory_stats(); m, tok = load(FastModel, "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit", max_seq_length = 1024, load_in_4bit = True, use_exact_model_name = True); R["peak"] = torch.cuda.max_memory_allocated() >> 20; FastModel.for_inference(m)
        R["ids_1"] = hashlib.sha256(str(greedy(m, tok, ["The capital of France is"], 16)[0]).encode()).hexdigest()[:10]; R["dtypes"] = {str(k): sum(p.dtype == k for p in m.parameters()) for k in {p.dtype for p in m.parameters()}}
    elif cell == "vis":
        from unsloth.trainer import UnslothVisionDataCollator; from PIL import Image, ImageDraw
        m, tok = load(FastVisionModel, "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit", load_in_4bit = True, use_exact_model_name = True, use_gradient_checkpointing = "unsloth"); m = lora(FastVisionModel, m, finetune_vision_layers = True, finetune_language_layers = True, finetune_attention_modules = True, finetune_mlp_modules = True)
        def pic(i): im = Image.new("RGB", (336, 280), (40 + 7 * i % 200, 90, 160)); d = ImageDraw.Draw(im); d.rectangle((20 + i, 40, 120 + 2 * i, 200), fill = (250, 200 - i, 10)); d.ellipse((180, 60 + i, 300, 180 + i), fill = (10, 220, 30 + i)); return im
        ds = [dict(messages = [dict(role = "user", content = [dict(type = "text", text = "Describe the shapes."), dict(type = "image", image = pic(i))]), dict(role = "assistant", content = [dict(type = "text", text = f"A yellow box that is {100 + i} pixels wide and a green circle, picture {i}.")])]) for i in range(30)]
        FastVisionModel.for_training(m); go(trl.SFTTrainer(model = m, processing_class = tok, data_collator = UnslothVisionDataCollator(m, tok), train_dataset = ds, callbacks = [ck], args = trl.SFTConfig(remove_unused_columns = False, dataset_text_field = "", dataset_kwargs = dict(skip_prepare_dataset = True), max_length = 1024, **common(10, 1))), 3)
        FastVisionModel.for_inference(m); e = tok(text = tok.apply_chat_template(ds[3]["messages"][:1], add_generation_prompt = True, tokenize = False), images = [pic(3)], add_special_tokens = False, return_tensors = "pt").to("cuda")
        R["answer"] = tok.decode(m.generate(**e, max_new_tokens = 24, do_sample = False)[0][e["input_ids"].shape[1]:], skip_special_tokens = True)[:90]
    elif cell == "moe":   # random weights; DIR made by moe.py; half of the layers stay in RAM
        d = os.environ["MOE_DIR"]; m, tok = load(FastModel, d, max_seq_length = 1024, load_in_4bit = True, offload_layers = 4)
        m = FastModel.get_peft_model(m, r = 8, lora_alpha = 16, lora_dropout = 0, bias = "none", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing = "unsloth", random_state = 3407)
        ds = Dataset.from_dict(dict(text = [" ".join(f"x{(i * 7919 + j * 104729) % 30000 + 10}" for j in range(400)) for i in range(20)]))
        go(trl.SFTTrainer(model = m, processing_class = tok, train_dataset = ds, callbacks = [ck], args = trl.SFTConfig(dataset_text_field = "text", max_length = 512, **common(3, 2))), 0); R["experts_lora"] = any("expert" in n and "shared" not in n for n, p in m.named_parameters() if p.requires_grad)
        from unsloth.models import _decode_promote as dp
        sw = dp._live_swap(m); R["offloaded"] = 0 if sw is None else len(sw.indices)
        FastModel.for_inference(m); a = greedy(m, tok, ["x100 x200 x300 x400", "x7 x8 x9"], 24)[0]; b = greedy(m, tok, ["x100 x200 x300 x400", "x7 x8 x9"], 24)[0]; R["same_twice"] = a == b; R["ids_1"] = hashlib.sha256(str(a).encode()).hexdigest()[:10]
    elif cell == "save":
        m, tok = load(FastLanguageModel, S, max_seq_length = 2048, load_in_4bit = False); m = lora(FastLanguageModel, m, target_modules = ALL)
        ds = Dataset.from_dict(dict(text = chat(tok, [text(10 * i, 400) for i in range(40)]))); go(trl.SFTTrainer(model = m, processing_class = tok, train_dataset = ds, callbacks = [ck], args = trl.SFTConfig(dataset_text_field = "text", max_length = 512, **common(18, 2))), 6)
        FastLanguageModel.for_inference(m); P = ["<|im_start|>user\nList every integer from 5 through 40, followed by its square and cube.<|im_end|>\n<|im_start|>assistant\n"]; want, _ = greedy(m, tok, P, 48); R["head"] = want[0][:12]
        def same(b): return sum(x == y for x, y in zip(want[0], b[0]))
        def ggufs(): return {os.path.join(d, f) for d, _, fs in os.walk(".") for f in fs if f.endswith(".gguf")}
        def timed(name, f): t0 = time.time(); f(); R[name] = round(time.time() - t0, 1)
        timed("lora_s", lambda: (m.save_pretrained("lora"), tok.save_pretrained("lora"))); timed("merged_s", lambda: m.save_pretrained_merged("merged", tok, save_method = "merged_16bit")); R["merged_mb"] = sum(os.path.getsize(f"merged/{f}") for f in os.listdir("merged")) >> 20
        g = None
        try: timed("gguf_s", lambda: m.save_pretrained_gguf("gg", tok, quantization_method = "q8_0")); g = max(ggufs(), key = os.path.getsize); R["gguf"] = [os.path.basename(g), os.path.getsize(g) >> 20]
        except Exception as e: R["gguf_error"] = f"{type(e).__name__}: {e}"[:300]; traceback.print_exc()
        del m; free()
        for n in ("lora", "merged"): m, t2 = FastLanguageModel.from_pretrained(n, max_seq_length = 2048, load_in_4bit = False); FastLanguageModel.for_inference(m); R[n + "_same_of_48"] = same(greedy(m, t2, P, 48)[0]); del m; free()
        if g: h = transformers.AutoModelForCausalLM.from_pretrained(os.path.dirname(g) or ".", gguf_file = os.path.basename(g), dtype = torch.float32).to("cuda"); R["gguf_same_of_48"] = same(greedy(h, t2, P, 48)[0])
    elif cell.startswith("grpo"):   # grpo: seeded | grpop: top_p = 0.9 in the config | grpov: top_p = 0.9 in vllm_sampling_params | grpoc: as grpop, and the config is changed for a next trial after the trainer was made
        m, tok = load(FastLanguageModel, "unsloth/Qwen3-0.6B-bnb-4bit", max_seq_length = 512, load_in_4bit = True, use_exact_model_name = True, fast_inference = True, max_lora_rank = 16, gpu_memory_utilization = 0.45); m = lora(FastLanguageModel, m, target_modules = ALL); seen = []
        def reward(completions, **k): t = [c if isinstance(c, str) else c[0]["content"] for c in completions]; seen.append(hashlib.sha256("|".join(t).encode()).hexdigest()[:8]); return [float(x.count("e")) / 20 for x in t]
        from vllm import SamplingParams
        ds = Dataset.from_dict(dict(prompt = [[dict(role = "user", content = f"Name {i % 7 + 2} animals and say why.")] for i in range(20)]))
        more = dict(grpo = dict(vllm_sampling_params = SamplingParams(seed = 3407, max_tokens = 96)), grpop = dict(top_p = 0.9), grpov = dict(vllm_sampling_params = SamplingParams(seed = 3407, max_tokens = 96, top_p = 0.9)), grpoc = dict(top_p = 0.9))[cell]
        cfg = trl.GRPOConfig(num_generations = 4, max_completion_length = 96, temperature = 1.0, use_vllm = True, vllm_importance_sampling_correction = True, **more, **common(4, 4)); tr = trl.GRPOTrainer(model = m, processing_class = tok, reward_funcs = [reward], train_dataset = ds, callbacks = [ck], args = cfg)
        if cell == "grpoc": cfg.top_p = 0.5
        go(tr, 1); R["answers"] = seen; R["logp"] = {k.split("sampling/")[-1]: [round(h[k], 5) for h in tr.state.log_history if k in h] for k in sorted({k for h in tr.state.log_history for k in h if "logp_diff" in k or "ratio/mean" in k})}
        if not R["logp"]: raise SystemExit("no sampled against scored log probabilities in the log")
        import vllm; R["vllm"] = vllm.__version__; m.save_lora("glora")
        p = tok.apply_chat_template([dict(role = "user", content = "Name three colors of the rainbow.")], tokenize = False, add_generation_prompt = True); R["trained_answer"] = m.fast_generate([p], sampling_params = SamplingParams(temperature = 0, max_tokens = 24), lora_request = m.load_lora("glora"))[0].outputs[0].text[:80]
    else: raise SystemExit("no such cell " + cell)
except BaseException as e:
    R["error"] = f"{type(e).__name__}: {e}"[:400]; traceback.print_exc()
try:
    import dump; dump.paths(R)
except Exception as e: R["paths_error"] = repr(e)[:200]
R["total_s"] = round(time.time() - t00)
if RANK == 0 or "error" in R: print("REL", json.dumps(R), flush = True)
sys.stdout.flush(); os._exit(1 if "error" in R else 0)
