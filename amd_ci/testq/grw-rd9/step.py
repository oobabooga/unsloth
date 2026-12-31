import os, sys, json, time; import unsloth; from unsloth import FastModel as F; import torch
from datasets import Dataset; from trl import SFTConfig, SFTTrainer
name, tag = sys.argv[1:3]; card = torch.cuda.is_available(); sync = torch.cuda.synchronize if card else (lambda: None); L, STEPS = int(os.environ.get("LEN", 512)), int(os.environ.get("STEPS", 8))
m, tok = F.from_pretrained(name, max_seq_length = L, load_in_4bit = os.environ.get("FOUR") == "1", dtype = torch.bfloat16, **(dict(offload_layers = "auto") if "offload" in sys.argv else {}))
tok = getattr(tok, "tokenizer", tok)
t0 = dict(r = 16, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 3407)
m = F.get_peft_model(m, **t0, **(dict(target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]) if "offload" in sys.argv else dict(finetune_vision_layers = False)))
g = torch.Generator().manual_seed(3); vocab = min(len(tok), 200000); rows = [dict(input_ids = torch.randint(10, vocab, (L,), generator = g).tolist()) for _ in range(2 * STEPS)]
a = SFTConfig(output_dir = "o", per_device_train_batch_size = 2, max_steps = STEPS, learning_rate = 1e-4, logging_steps = 1, report_to = "none", save_strategy = "no", dataset_kwargs = dict(skip_prepare_dataset = True), max_length = L, seed = 3407, remove_unused_columns = False)
t = SFTTrainer(model = m, processing_class = tok, train_dataset = Dataset.from_list(rows), args = a); step, S = t.training_step, []
def timed(*x, **k):
    if card: torch.cuda.reset_peak_memory_stats() if len(S) == STEPS // 2 else None
    sync(); s = time.perf_counter(); r = step(*x, **k); sync(); S.append(round(time.perf_counter() - s, 3))
    return r
t.training_step = timed; T0 = time.perf_counter(); t.train(); print("TRAIN", round(time.perf_counter() - T0, 2)); 
L_ = [x for x in m.modules() if type(x).__name__.endswith("DecoderLayer")]
C = torch._dynamo.utils.counters
print("FIRST", json.dumps(dict(tag = tag, median = sorted(S[3:])[len(S[3:]) // 2], low = min(S[3:]), peak_mib = torch.cuda.max_memory_allocated() >> 20 if card else 0, model = name.split("/")[-1], first = S[0], second = S[1], rest = S[2:], graphs = C["stats"].get("unique_graphs"), frames = C["frames"].get("ok"), loss = [round(h["loss"], 5) for h in t.state.log_history if "loss" in h], norm = [round(float(h["grad_norm"]), 4) for h in t.state.log_history if "grad_norm" in h], peak = torch.cuda.max_memory_allocated() >> 20 if card else 0, torch = torch.__version__, card = torch.cuda.get_device_name() if card else "cpu")), flush = True); os._exit(0)

