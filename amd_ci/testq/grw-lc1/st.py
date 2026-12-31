# st.py DIR TAG : LoRA SFT steps of 2 rows with SFTTrainer. Env: GC (True or unsloth), LEN, STEPS, FIXED=1 (all rows as long as LEN), ATTN=1. Times are taken outside compiled code
import json, os, sys, time; import unsloth, unsloth_zoo; from unsloth import FastModel as F, FastLanguageModel as FL; import torch, transformers, trl
import torch._dynamo.output_graph as og; ADDR = []; was = og.OutputGraph.install_global_by_id
def by_id(self, prefix, value):
    if isinstance(value, torch.Tensor): ADDR.append(f"{prefix} {str(value.dtype)[6:]}{list(value.shape)}")
    return was(self, prefix, value)
og.OutputGraph.install_global_by_id = by_id   # a tensor stored under its address: the fault this test looks for
from datasets import Dataset; from trl import SFTConfig, SFTTrainer
d, tag = sys.argv[1:3]; E = os.environ.get; card = torch.cuda.is_available(); sync = torch.cuda.synchronize if card else (lambda: None); L, N = int(E("LEN", 512)), int(E("STEPS", 12)); gc = True if E("GC") == "True" else "unsloth"
gg = [f for f in os.listdir(d) if f.endswith(".gguf")]; F = FL if gg else F
print("TREES", transformers.__version__, trl.__version__, torch.__version__, unsloth.__file__, unsloth_zoo.__file__, flush = True)
m, tok = F.from_pretrained(d, max_seq_length = L, dtype = torch.bfloat16, **(dict(gguf_file = gg[0], gguf_packed = True, load_in_4bit = False) if gg else {"nf4": dict(load_in_4bit = True), "int8": dict(load_in_4bit = False, load_in_8bit = True), "bf16": dict(load_in_4bit = False)}[E("FMT", "nf4")])); tok = getattr(tok, "tokenizer", tok)
at = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
m = F.get_peft_model(m, r = 16, lora_alpha = 16, target_modules = at + ([] if E("ATTN") else ["gate_proj", "up_proj", "down_proj"]), use_gradient_checkpointing = gc, random_state = 3407)
g = torch.Generator().manual_seed(3); cut = [0] * 8 if E("FIXED") else [0, 9, 3, 3, 1, 14, 5, 2]
rows = [dict(input_ids = torch.randint(10, 30000, (L - cut[i % 8],), generator = g).tolist()) for i in range(N) for _ in range(2)]
a = SFTConfig(output_dir = "o", per_device_train_batch_size = 2, max_steps = N, learning_rate = 1e-4, logging_steps = 1, report_to = "none", save_strategy = "no", dataset_kwargs = dict(skip_prepare_dataset = True), max_length = L, seed = 3407, remove_unused_columns = False)
t = SFTTrainer(model = m, processing_class = tok, train_dataset = Dataset.from_list(rows), args = a); step, S, PK = t.training_step, [], []
def timed(*x, **k):
    if card: torch.cuda.reset_peak_memory_stats()
    sync(); s = time.perf_counter(); r = step(*x, **k); sync(); S.append(round(time.perf_counter() - s, 4)); PK.append(torch.cuda.max_memory_allocated() >> 20 if card else 0); return r
t.training_step = timed; t.train()
from unsloth.models import _block_compile as bc; C = torch._dynamo.utils.counters; r = sorted(S[len(S) // 3:]); st = getattr(bc, "_CUDAGRAPH_STATE", {}); recorded = None
try:
    from torch._inductor import cudagraph_trees as ct; man = ct.get_manager(0, create_if_none_exists = False); recorded = 0 if man is None else next(man.graph_counter)
except Exception as e: recorded = type(e).__name__
print("CHECKPOINT", sorted({str(getattr(x, "_gradient_checkpointing_func", None))[:160] for x in m.modules() if type(x).__name__.endswith("DecoderLayer")}))
ls = [round(h["loss"], 5) for h in t.state.log_history if "loss" in h]; one = lambda c, k: C[c].get(k, 0)
print("RUN", json.dumps(dict(tag = tag, first = S[0], second = S[1], median_ms = round(1000 * r[len(r) // 2], 1), low_ms = round(1000 * r[0], 1), peak = PK[0], peak_later = max(PK[2:] or [0]), frames = one("frames", "ok"), graphs = one("stats", "unique_graphs"), aot_miss = one("aot_autograd", "autograd_cache_miss"), aot_hit = one("aot_autograd", "autograd_cache_hit"), fx_miss = one("inductor", "fxgraph_cache_miss"), fx_hit = one("inductor", "fxgraph_cache_hit"), cuda_graphs = recorded, by_address = sorted(set(ADDR)), compile_s = round(sum(torch._dynamo.utils.compilation_time_metrics.get("_compile.compile_inner", [0])), 1), kept = sum(bool(x.__dict__.get("_unsloth_skip_checkpoint")) for x in m.modules()), layers = sum(type(x).__name__.endswith("DecoderLayer") for x in m.modules()), loss = ls[:3] + ls[-1:], norm = [round(float(h["grad_norm"]), 5) for h in t.state.log_history if "grad_norm" in h][:3])), flush = True)
print("STATE", str({k: v for k, v in dict(st).items() if isinstance(v, (int, float, str, bool, type(None)))})[:600]); print("BLOCKS", str(bc.get_block_compile_stats())[:700], flush = True); print("DONE", flush = True); os._exit(0)
