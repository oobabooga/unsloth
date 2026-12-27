"""Whole LoRA steps of a GGUF model, dense weights unpacked with the old / new kernels. gstep.py OUT REPO FILE ; env DQ=0 old, 1 new"""
import json, os, statistics as st, sys, time
OUT, REPO, FILE = sys.argv[1:4]; ON = os.environ.get("DQ", "1") == "1"
import unsloth, torch, datasets, transformers
from unsloth import FastLanguageModel as FM
from trl import SFTConfig, SFTTrainer
from unsloth_zoo.gguf_kernels import ops as o
if hasattr(o, "_RADEON_OFF_FOR_TEST"): o._RADEON_OFF_FOR_TEST = not ON
else: o._DENSE_Q4_K_MIN = 0; o._dense_q4_k_card = lambda index: ON
seen = {}; real = o._dense_q4_k
def spy(t, d, n, i): r = real(t, d, n, i); seen[(int(t), n, bool(r))] = seen.get((int(t), n, bool(r)), 0) + 1; return r
o._dense_q4_k = spy
C = torch.cuda; H = os.path.dirname(os.path.abspath(__file__)); m, tok = FM.from_pretrained(REPO, gguf_file = FILE, gguf_packed = True, max_seq_length = 2048, dtype = None, load_in_4bit = False)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, random_state = 3407, use_gradient_checkpointing = "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
rows = json.load(open(H + "/rows.json")); ids = tok("\n\n".join(f"User: {r['p']}\n\nAssistant: {r['a']}" for r in rows), add_special_tokens = False)["input_ids"]
while len(ids) < 60000: ids = ids + ids
class CB(transformers.TrainerCallback):
    def __init__(s): s.t, s.loss = [], []
    def on_step_begin(s, a, state, c, **k): C.synchronize(); s.b = time.perf_counter()
    def on_step_end(s, a, state, c, **k): C.synchronize(); s.t.append((time.perf_counter() - s.b) * 1e3)
    def on_log(s, a, state, c, logs = None, **k):
        if "loss" in logs: s.loss.append(round(float(logs["loss"]), 4))
res = {}
for T in (512, 2048):
    n = 14; ds = datasets.Dataset.from_list([{"input_ids": (x := ids[i * T % 40000:][:T]), "labels": x, "attention_mask": [1] * T} for i in range(n + 2)]); cb = CB(); C.reset_peak_memory_stats()
    SFTTrainer(model = m, processing_class = tok, train_dataset = ds, args = SFTConfig(per_device_train_batch_size = 1, gradient_accumulation_steps = 1, max_steps = n, learning_rate = 2e-4, logging_steps = 1, output_dir = "o/t", report_to = "none", save_strategy = "no", max_length = T, seed = 3407, optim = "adamw_8bit", warmup_steps = 0, dataset_kwargs = {"skip_prepare_dataset": True}, remove_unused_columns = False), callbacks = [cb]).train(); v = cb.t[4:]
    res[T] = dict(ms = round(st.median(v), 1), lo = round(min(v), 1), hi = round(max(v), 1), peak = round(C.max_memory_allocated() / 2**30, 3), loss = cb.loss[::4]); print("GS", FILE, "new" if ON else "old", T, res[T], flush = True); json.dump(res, open(OUT, "w"))
from unsloth.models import gguf_packed as gp
FM.for_inference(m)
if hasattr(gp, "_ON_ROCM") and os.environ.get("EVAL", "1") == "1":
    with torch.inference_mode():
        for T in (128, 1024, 2047):
            x = torch.tensor(ids[:T], device = "cuda")[None]; R = {0: [], 1: []}; mask = torch.ones_like(x)
            for r in range(8):
                for a in ((0, 1, 1, 0) if r % 2 else (1, 0, 0, 1)):
                    gp._ON_ROCM = not a; m(input_ids = x, attention_mask = mask, use_cache = False); C.synchronize(); s = time.perf_counter()
                    for _ in range(3): m(input_ids = x, attention_mask = mask, use_cache = False)
                    C.synchronize(); R[a].append((time.perf_counter() - s) / 3 * 1e3)
            v = [round(st.median(R[a]), 1) for a in (0, 1)]; res[f"eval{T}"] = v; print("GS reading", T, "tokens, ms: LoRA after / inside", v, round(v[1] / v[0], 3), "spread", [round(max(R[a]) - min(R[a]), 1) for a in (0, 1)], flush = True); json.dump(res, open(OUT, "w"))
print("GS seen", dict(list(seen.items())[:8]), flush = True)
