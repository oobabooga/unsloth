"""train.py MODEL TAG [steps]: SFT with padded rows of changing length, first steps timed."""
import os, sys, time, json; T = time.time()
import cst_splt as splt
import unsloth
from unsloth import FastModel
import torch, datasets, transformers
from trl import SFTConfig, SFTTrainer
splt.install(); MODEL, TAG = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 6
import torch._inductor.config as IC, statistics, hashlib
def peak_rss():
    try: import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError: import psutil; return psutil.Process().memory_info().peak_wset / 1e9
print("ENV", TAG, torch.__version__, transformers.__version__, "threads", IC.compile_threads, "cpus", len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(), torch.cuda.get_device_name(0), unsloth.__file__, "import_s", round(time.time() - T, 1), flush = True)
splt.mark("load"); m, tok = FastModel.from_pretrained(MODEL, max_seq_length = 1024, load_in_4bit = True, dtype = None)
splt.mark("lora"); m = FastModel.get_peft_model(m, r = 16, lora_alpha = 16, random_state = 3407, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], use_gradient_checkpointing = "unsloth")
import random; random.seed(1); W = "the quick brown fox jumps over a lazy dog while seven wizards mix strong potions in old copper kettles".split()
rows = [{"text": " ".join(random.choice(W) for _ in range(random.randint(80, 600)))} for _ in range(64)]; ms = []; loss = []
class CB(transformers.TrainerCallback):
    def on_step_begin(s, *a, **k): s.b = time.time(); splt.mark("step")
    def on_step_end(s, *a, **k): torch.cuda.synchronize(); ms.append(round((time.time() - s.b) * 1e3))
    def on_log(s, a, st, c, logs = None, **k): logs and "loss" in logs and loss.append(round(float(logs["loss"]), 5))
tr = SFTTrainer(model = m, processing_class = tok, train_dataset = datasets.Dataset.from_list(rows), callbacks = [CB()], args = SFTConfig(per_device_train_batch_size = 2, gradient_accumulation_steps = 1, max_steps = N, learning_rate = 1e-4, logging_steps = 1, report_to = "none", save_strategy = "no", seed = 3407, output_dir = "o_" + TAG, dataset_text_field = "text", max_length = 1024))
splt.mark("train"); torch.cuda.reset_peak_memory_stats(); tr.train()
from unsloth.models._block_compile import get_block_compile_stats
print("TRAIN", TAG, json.dumps(dict(step_ms = ms, loss = loss, peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2), total_s = round(time.time() - T, 1), warm_ms = statistics.median(ms[-6:]), rss_gb = round(peak_rss(), 2), adapter = hashlib.sha256(b"".join(p.detach().float().cpu().numpy().tobytes() for n, p in sorted(m.named_parameters()) if p.requires_grad)).hexdigest()[:12], threaded = getattr(sys.modules.get("unsloth_zoo.inductor_thread_compile"), "threaded_kernel_count", lambda: None)(), graphs = len(splt.COMP),  blocks = str(get_block_compile_stats())[:300])), flush = True)
