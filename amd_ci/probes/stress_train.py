"""QLoRA with a new row length every step. --lr 0 keeps the weights fixed, so two runs with different attention kernels must give the same loss
and gradients per step. Records loss, grad norm, LoRA grads of the first --grads steps, and which attention kernels ran."""
import argparse, json, os, random, sys, time, traceback
ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True); ap.add_argument("--model", default = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit")
ap.add_argument("--bs", type = int, default = 1); ap.add_argument("--steps", type = int, default = 200); ap.add_argument("--lr", type = float, default = 2e-4)
ap.add_argument("--max", type = int, default = 8192); ap.add_argument("--dtype", default = "bfloat16"); ap.add_argument("--gc", default = "unsloth")
ap.add_argument("--packing", action = "store_true"); ap.add_argument("--grads", type = int, default = 0); ap.add_argument("--cpu", action = "store_true")
a = ap.parse_args()
r = {"args": vars(a), "ok": False, "loss": [], "gnorm": [], "step_ms": [], "tokens": [], "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH", "TORCH_"))}}
dump = lambda: json.dump(r, open(a.out, "w"), indent = 1, default = str)
if a.cpu: import cpu_shim
import unsloth
from unsloth import FastLanguageModel
import torch, transformers
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
CUDA = torch.cuda.is_available()
sync = torch.cuda.synchronize if CUDA else (lambda: None)


class Cb(transformers.TrainerCallback):
    def on_step_begin(self, *x, **k):
        sync(); self.t = time.perf_counter()

    def on_pre_optimizer_step(self, args, state, control, model = None, **k):
        g = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
        r["gnorm"].append(float(torch.stack([x.float().norm() for _, x in g]).norm()))
        if state.global_step < a.grads:
            saved.append({n: x.detach().float().cpu().clone() for n, x in g})

    def on_step_end(self, *x, **k):
        sync(); r["step_ms"].append(round((time.perf_counter() - self.t) * 1e3, 1))
        if len(r["step_ms"]) % 10 == 0: dump()

    def on_log(self, args, state, control, logs = None, **k):
        if logs and "loss" in logs: r["loss"].append(float(logs["loss"]))


saved = []
try:
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = a.max, load_in_4bit = not a.cpu, dtype = getattr(torch, a.dtype), **({"use_gradient_checkpointing": True} if a.cpu else {}))
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = True if a.gc == "true" else a.gc,
                                             target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if a.lr == 0:   # lora_B starts at zero, which would leave every lora_A gradient zero
        torch.manual_seed(1)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n: p.copy_(torch.randn(p.shape, dtype = torch.float32).to(p) * 0.02)
    if a.dtype == "float32":
        sys.path.insert(1, os.path.dirname(os.path.abspath(__file__))); import true_fp32; true_fp32.force(model, stamp = not os.environ.get("AMDT_NO_STAMP"))
    rng = random.Random(11)
    words = "the model reads a long row of text and learns which value comes after each other one while radeon cards train it".split()
    rows, n = [], a.steps * a.bs * (3 if a.packing else 1)
    for i in range(n):
        lo, hi = [(16, 256), (256, 1024), (1024, a.max // 2), (a.max // 2, a.max)][rng.randrange(4)]
        rows.append(" ".join(rng.choice(words) + str(rng.randrange(10)) for _ in range(max(4, rng.randint(min(lo, hi - 1), hi) // 3))))
    tr = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_dict({"text": rows}), callbacks = [Cb()],
                    args = SFTConfig(dataset_text_field = "text", packing = a.packing, per_device_train_batch_size = a.bs, gradient_accumulation_steps = 1, max_steps = a.steps,
                                     learning_rate = a.lr, warmup_steps = 0, logging_steps = 1, optim = "adamw_8bit", weight_decay = 0.0, seed = 3407, report_to = "none",
                                     save_strategy = "no", output_dir = a.out + "_t", max_grad_norm = 1e9 if a.lr == 0 else 1.0))
    il = tr.compute_loss
    def cl(m, x, *y, **k):
        r["tokens"].append(list(x["input_ids"].shape)); return il(m, x, *y, **k)
    tr.compute_loss = cl
    if a.dtype == "float32" and not os.environ.get("AMDT_NO_STAMP"): true_fp32.trainer(tr)
    tr.train()
    if a.dtype == "float32": r["precision_seen"] = true_fp32.check()
    r["peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20) if CUDA else 0
    if CUDA and torch.version.hip:
        from unsloth.utils.rocm_sdpa_check import rocm_sdpa_verdict
        r["verdict"] = {k: str(v)[:300] for k, v in rocm_sdpa_verdict(0).items()}
    if saved: torch.save(saved, a.out + ".grads.pt")
    import math
    r["ok"] = len(r["loss"]) == a.steps and all(math.isfinite(x) for x in r["loss"] + r["gnorm"])
except BaseException as e:
    r["error"] = f"{type(e).__name__}: {str(e)[:800]}"; r["tb"] = traceback.format_exc()[-3000:]; traceback.print_exc()
m = sys.modules.get('unsloth.kernels.rocm_attention')
r['tiled'] = dict(m.ROCM_TILED_STATS) if m else None
dump()
print("TRAIN ok", r["ok"], "steps", len(r["loss"]), r.get("error"), flush = True)
os._exit(0 if r["ok"] else 1)
