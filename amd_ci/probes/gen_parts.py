"""Where a token of a GRPO-like generate() goes: ms per token at 4 rows by prompt / answer length and by sampling setting, graphs off and on. argv: OUT MODEL KIND"""
import json, os, statistics, sys, time, unsloth, torch
from unsloth import FastLanguageModel as FM
out, name, kind = sys.argv[1:4]; r = {"ok": False, "ms": {}, "card": torch.cuda.get_device_name(0)}
m, t = FM.from_pretrained(name, max_seq_length = 1024, load_in_4bit = kind == "4bit", dtype = None)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]); FM.for_inference(m)
S = {"greedy": dict(do_sample = False), "greedy_no_min": dict(do_sample = False, nomin = True), "sample": dict(do_sample = True, temperature = 1.0, top_k = 0, top_p = 1.0), "sample_topk50": dict(do_sample = True, temperature = 1.0, top_k = 50, top_p = 1.0), "sample_topp": dict(do_sample = True, temperature = 1.0, top_k = 0, top_p = 0.95)}
C = [(24, 128, "greedy"), (150, 128, "greedy"), (150, 256, "greedy"), (24, 256, "greedy"), (150, 256, "greedy_no_min"), (150, 256, "sample"), (150, 256, "sample_topk50"), (150, 256, "sample_topp")]


def run(L, new, s, g, tl = False):
    os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = g; k = dict(S[s]); nomin = k.pop("nomin", False); x = torch.randint(100, 9000, (1, L), device = "cuda").expand(4, L).contiguous(); torch.cuda.synchronize(); a = time.perf_counter()
    with torch.no_grad(): o = m.generate(input_ids = x, attention_mask = torch.ones_like(x), max_new_tokens = new, pad_token_id = 0, use_cache = True, **({"eos_token_id": None} if nomin else {"min_new_tokens": new}), **k)
    torch.cuda.synchronize(); return (time.perf_counter() - a) / (o.shape[1] - L) * 1e3


for g in ("1", "0"): run(24, 32, "sample", g)
for rnd in range(4):
    for g in (("0", "1") if rnd % 2 else ("1", "0")):
        for L, new, s in C: r["ms"].setdefault(f"prompt {L} new {new} {s} graphs {g}", []).append(round(run(L, new, s, g), 3))
r["median"] = {k: statistics.median(v[1:]) for k, v in r["ms"].items()}
for L, new, s in C: print("PART", L, new, s, "graphs off", r["median"][f"prompt {L} new {new} {s} graphs 0"], "on", r["median"][f"prompt {L} new {new} {s} graphs 1"], flush = True)
json.dump(r, open(out, "w"), indent = 1)
from torch.profiler import profile, ProfilerActivity as A
for g in ("1", "0"):
    with profile(activities = [A.CPU, A.CUDA]) as p: run(150, 48, "sample", g)
    e = p.key_averages(); top = sorted(e, key = lambda x: -getattr(x, "self_device_time_total", 0))[:14]; r[f"device_us_per_token_graphs_{g}"] = {x.key[:90]: [round(x.self_device_time_total / 48, 1), x.count] for x in top}; cpu = sorted(e, key = lambda x: -x.self_cpu_time_total)[:12]; r[f"cpu_us_per_token_graphs_{g}"] = {x.key[:90]: [round(x.self_cpu_time_total / 48, 1), x.count] for x in cpu}
    print("PART profile graphs", g, json.dumps(r[f"device_us_per_token_graphs_{g}"])[:900], flush = True)
r["ok"] = True; json.dump(r, open(out, "w"), indent = 1); print("PART done", flush = True); os._exit(0)
