# mem.py MODEL TAG LEFT_GIB : graphics memory after each of the first training steps on a card with LEFT_GIB free (0: nothing held)
import os, sys, unsloth; from unsloth import FastModel as F; import torch, time, json
from datasets import Dataset; from trl import SFTConfig, SFTTrainer
name, tag, left = sys.argv[1], sys.argv[2], float(sys.argv[3]); G = 2 ** 30; L = 512; STEPS = 6
m, tok = F.from_pretrained(name, max_seq_length = L, load_in_4bit = True); tok = getattr(tok, "tokenizer", tok)
m = F.get_peft_model(m, r = 16, lora_alpha = 16, use_gradient_checkpointing = "unsloth", random_state = 3407, finetune_vision_layers = False)
g = torch.Generator().manual_seed(3); rows = [dict(input_ids = torch.randint(10, len(tok), (L,), generator = g).tolist()) for _ in range(2 * STEPS)]
a = SFTConfig(output_dir = "o", per_device_train_batch_size = 2, max_steps = STEPS, learning_rate = 1e-4, logging_steps = 1, report_to = "none", save_strategy = "no", dataset_kwargs = dict(skip_prepare_dataset = True), max_length = L, seed = 3407); os.environ.get('PASS') == '0' and setattr(a, 'padding_free', False)
import unsloth.kernels.moe.autotune_cache as AC; from unsloth.models import _block_compile as bc
_tune = AC._run_moe_autotuning; N = [0]; D = torch.device("cuda", 0)
def show(what):
    torch.cuda.synchronize(); free, total = torch.cuda.mem_get_info(); r, al = torch.cuda.memory_reserved(), torch.cuda.memory_allocated(); need = bc._graph_memory_need(total)
    print("MEM", tag, what, f"reserved {(r - H) / G:.2f} allocated {(al - H) / G:.2f} idle {(r - al) / G:.2f} free {free / G:.2f} need {need / G:.2f} of {total / G:.1f} GiB | free alone {'ok' if free >= need else 'NO'} | free + idle {'ok' if bc._graph_memory_ok(D) else 'NO'}", flush = True)
def tuned(*x, **k):
    show(f"before tuning {x[:3]}"); r = _tune(*x, **k); show("after tuning"); return r
AC._run_moe_autotuning = tuned; H = 0; hold = None
torch.cuda.empty_cache()
if left:
    free, _ = torch.cuda.mem_get_info(); H = max(0, int(free - left * G)); hold = torch.empty(H, dtype = torch.uint8, device = "cuda"); H = hold.numel()
t = SFTTrainer(model = m, processing_class = tok, train_dataset = Dataset.from_list(rows), args = a); show("trainer made")
show("before training"); step = t.training_step
def one(*x, **k):
    if N[0] == 0: show("start of step 1")
    r = step(*x, **k); N[0] += 1; show(f"after step {N[0]}") if N[0] in (1, 2, 4, 12) else None; return r
t.training_step = one
try: t.train()
except Exception as e: print("RAISED", tag, "after step", N[0], type(e).__name__, str(e)[:200].replace("\n", " "), flush = True); raise
from unsloth_zoo.temporary_patches import moe_utils as mu
print("DONE", tag, "backend", mu.select_moe_backend(), "traced path", hasattr(mu, "_traced_triton_moe_configs"), "loss", [round(h["loss"], 4) for h in t.state.log_history if "loss" in h], "graphs", bc._CUDAGRAPH_STATE["auto"].get("decision"), bc._auto_platform_reason(), torch.cuda.get_device_name(), torch.__version__, flush = True)
os._exit(0)
