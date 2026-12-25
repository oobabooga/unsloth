"""outlier.py OUT GRADS ref|cmp [--batches N] [--jitters K] [--max M] [--cpu]
LoRA gradients of the batches of stress_train.py at fixed weights, each batch K times with every LoRA value moved by about 1e-4 of itself.
ref: real float32, kept in GRADS. cmp: bf16 with each attention route in one process, distance to GRADS per batch, jitter and route; GRADS is deleted."""
import argparse, collections, json, os, random, sys, time, traceback
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("grads"); ap.add_argument("what"); ap.add_argument("--batches", type = int, default = 24)
ap.add_argument("--jitters", type = int, default = 3); ap.add_argument("--max", type = int, default = 1536); ap.add_argument("--cpu", action = "store_true"); ap.add_argument("--model", default = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"); a = ap.parse_args()
if a.cpu: import cpu_shim
os.environ.setdefault("UNSLOTH_ROCM_TILED_ATTENTION", "all")
import unsloth, torch
from unsloth import FastLanguageModel
from datasets import Dataset
from torch.nn.attention import SDPBackend, sdpa_kernel
from trl import SFTConfig, SFTTrainer
REF = a.what == "ref"; ENV = "UNSLOTH_ROCM_TILED_ATTENTION"; r = {"ok": False, "args": vars(a), "rows": [], "torch": torch.__version__, "tree": unsloth.__file__}
dump = lambda: json.dump(r, open(a.out, "w"), indent = 1, default = str)
import true_fp32
kw = {"use_gradient_checkpointing": True} if a.cpu else {}
model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = a.max, load_in_4bit = True, dtype = torch.float32 if REF else torch.bfloat16, **kw)
model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = True if a.cpu else "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
P = [(n, p) for n, p in model.named_parameters() if p.requires_grad]; torch.manual_seed(1)
with torch.no_grad():
    for n, p in P:
        if "lora_B" in n: p.copy_(torch.randn(p.shape, dtype = torch.float32).to(p) * 0.02)
if REF: true_fp32.force(model)
rng = random.Random(11); words = "the model reads a long row of text and learns which value comes after each other one while radeon cards train it".split(); rows = []   # as stress_train.py --bs 2 --max 1536
for i in range(a.batches * 2):
    lo, hi = [(16, 256), (256, 1024), (1024, a.max // 2), (a.max // 2, a.max)][rng.randrange(4)]
    rows.append(" ".join(rng.choice(words) + str(rng.randrange(10)) for _ in range(max(4, rng.randint(min(lo, hi - 1), hi) // 3))))
tr = SFTTrainer(model = model, processing_class = tok, train_dataset = Dataset.from_dict({"text": rows}), args = SFTConfig(dataset_text_field = "text", per_device_train_batch_size = 2, gradient_accumulation_steps = 1,
    max_steps = a.batches, learning_rate = 0.0, warmup_steps = 0, logging_steps = 1, optim = "adamw_8bit", weight_decay = 0.0, seed = 3407, report_to = "none", save_strategy = "no", output_dir = a.out + "_t", max_grad_norm = 1e9))
if REF: true_fp32.trainer(tr)
base = {n: p.detach().float().cpu().clone() for n, p in P}; store = [] if REF else torch.load(a.grads); idx = [0]
MODES = ["ref"] if REF else ["math", "torch", "own"]; stats = sys.modules.get("unsloth.kernels.rocm_attention")


def grads(m, inputs, mode):
    global stats
    os.environ[ENV] = "all" if mode == "own" else "0"; tr.optimizer.zero_grad(set_to_none = True)
    for _, p in P: p.grad = None
    stats = stats or sys.modules.get("unsloth.kernels.rocm_attention"); before = stats.ROCM_TILED_STATS["calls"] if stats else 0
    import contextlib
    with sdpa_kernel(SDPBackend.MATH) if mode == "math" else contextlib.nullcontext():
        t = time.perf_counter()
        with tr.compute_loss_context_manager(): loss = tr.compute_loss(m, dict(inputs))
        loss.backward(); l = loss.item(); t = time.perf_counter() - t
    stats = stats or sys.modules.get("unsloth.kernels.rocm_attention")
    return l, {n: p.grad.detach().float().cpu() for n, p in P}, (stats.ROCM_TILED_STATS["calls"] if stats else 0) - before, t


def step(m, inputs, *x):
    b = idx[0]; idx[0] += 1; m.train(); inputs = tr._prepare_inputs(inputs)
    for j in range(a.jitters):
        g = torch.Generator().manual_seed(1000 * b + j)
        with torch.no_grad():
            for n, p in P: p.copy_((base[n] * (1 + (1e-4 * torch.randn(base[n].shape, generator = g) if j else 0))).to(p))
        for mode in MODES:
            l, G, calls, sec = grads(m, inputs, mode)
            if REF: store.append((l, G)); continue
            l0, G0 = store[b * a.jitters + j]; e = {n: (G[n] - G0[n]).norm().item() for n in G}; tot = sum(v * v for v in e.values()) ** .5; n0 = sum(v.norm().item() ** 2 for v in G0.values()) ** .5
            top = sorted(e, key = e.get, reverse = True)[:3]
            if "lengths" not in r: r["keys"] = sorted(inputs)
            row = {"batch": b, "jitter": j, "mode": mode, "tokens": list(inputs["input_ids"].shape), "rel": tot / n0, "gnorm_ref": n0, "gnorm": sum(v.norm().item() ** 2 for v in G.values()) ** .5, "dloss": l - l0, "loss_ref": l0, "own_calls": calls, "s": round(sec, 3),
                   "top": [(n.split("model.")[-1].replace(".default.weight", ""), round(e[n] / tot, 3), round(e[n] / G0[n].norm().clamp_min(1e-30).item(), 3)) for n in top], "by_layer": [round(sum(v * v for n, v in e.items() if f"layers.{k}." in n) ** .5 / n0, 4) for k in range(m.config.num_hidden_layers if hasattr(m, "config") else 16)]}
            r["rows"].append(row)
            if not a.cpu or b < 2: print("OUT", b, j, mode, row["tokens"], "rel", round(row["rel"], 4), "gnorm", round(n0, 3), "dloss", f"{row['dloss']:.1e}", "calls", calls, row["s"], row["top"][0], flush = True)
    dump(); return torch.zeros((), device = inputs["input_ids"].device)


tr.training_step = step
try:
    tr.train(); r["steps"] = idx[0]
    if REF: r["precision_seen"] = true_fp32.check(); torch.save(store, a.grads)
    else:
        os.remove(a.grads); S = collections.defaultdict(list)
        for q in r["rows"]: S[q["mode"]].append(q["rel"])
        r["summary"] = {k: {"n": len(v), "median": sorted(v)[len(v) // 2], "mean": sum(v) / len(v), "max": max(v), "over_0.1": sum(x > .1 for x in v)} for k, v in S.items()}; print("OUT summary", json.dumps(r["summary"]), flush = True)
    r["ok"] = idx[0] == a.batches
except BaseException as e: r["error"] = f"{type(e).__name__}: {str(e)[:600]}"; traceback.print_exc()
dump(); print("OUT done", r["ok"], r.get("precision_seen"), r.get("error"), flush = True); os._exit(0 if r["ok"] else 1)
