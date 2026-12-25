"""One generated token of any model with LoRA: card busy or waiting, which kernels, how many launches. 4 rows as GRPO, plus 1 row as a chat. argv: OUT MODEL KIND(4bit|16bit|gguf) [GGUF_FILE] [--cpu]"""
import collections, json, os, sys, time
CPU = "--cpu" in sys.argv; A_ = [x for x in sys.argv[1:] if x != "--cpu"]
if CPU: import cpu_shim
import unsloth, torch
from unsloth import FastModel as FM
from torch.profiler import profile, ProfilerActivity as A
out, name, kind = A_[:3]; NEW = 8 if CPU else 128; P = 4 if CPU else 32; kw = {"gguf_file": A_[3], "gguf_packed": True} if kind == "gguf" else {}
if CPU: kw["use_gradient_checkpointing"] = True
r = {"ok": False, "model": name, "kind": kind}; save = lambda: json.dump(r, open(out, "w"), indent = 1, default = str); sync = (lambda: None) if CPU else torch.cuda.synchronize
m, tok = FM.from_pretrained(name, max_seq_length = 1024, load_in_4bit = kind == "4bit", **kw)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none", random_state = 3407, use_gradient_checkpointing = True if CPU else "unsloth", finetune_vision_layers = False, finetune_language_layers = True)
torch.manual_seed(0)
with torch.no_grad():
    for n, p in m.named_parameters():
        if "lora_B" in n: p.normal_(0, 1e-4)


def gen(rows, n):
    torch.manual_seed(1); sync(); t = time.perf_counter()
    with torch.no_grad(): m.generate(input_ids = ids[:rows], attention_mask = torch.ones_like(ids[:rows]), do_sample = True, temperature = 1.0, max_new_tokens = n, min_new_tokens = n)
    sync(); return time.perf_counter() - t


ids = torch.randint(100, min(5000, m.get_input_embeddings().weight.shape[0]), (4, 120), device = m.device)
for rows in (4, 1):
    gen(rows, 8); a = sorted(gen(rows, NEW) for _ in range(3))[1]; b = sorted(gen(rows, 2) for _ in range(3))[1]; ms = (a - b) / (NEW - 2) * 1e3
    with profile(activities = [A.CPU] + ([] if CPU else [A.CUDA])) as p: gen(rows, P)
    K, busy, last, R = collections.defaultdict(lambda: [0, 0.0]), 0.0, 0.0, collections.Counter()
    for e in sorted(p.events(), key = lambda e: e.time_range.start):
        if str(getattr(e, "device_type", "")).endswith("CUDA"):
            K[e.name][0] += 1; K[e.name][1] += e.time_range.elapsed_us() / 1e3; s, f = max(e.time_range.start, last), e.time_range.end; busy += max(0.0, f - s) / 1e3; last = max(last, f)
        elif e.name.startswith("hip"): R[e.name] += 1
    top = sorted(((k[:110], n, round(t / P, 3)) for k, (n, t) in K.items()), key = lambda z: -z[2]); ops = sorted(((e.key, e.count, round(getattr(e, "self_device_time_total", 0) / 1e3 / P, 3), round(e.self_cpu_time_total / 1e3 / P, 3)) for e in p.key_averages()), key = lambda z: -z[2])
    r[f"rows {rows}"] = {"ms_per_token": round(ms, 2), "card_busy_ms_per_token_profiled": round(busy / P, 2), "launches_per_token": round(sum(n for n, _ in K.values()) / P, 1), "kernels_ms_per_token": top[:45], "ops_card_ms": ops[:45], "ops_cpu_ms": sorted(ops, key = lambda z: -z[3])[:25], "runtime": dict(R.most_common(12))}; save()
    print("TOKEN", name, kind, "rows", rows, {k: r[f"rows {rows}"][k] for k in ("ms_per_token", "card_busy_ms_per_token_profiled", "launches_per_token")}, flush = True)
    for z in top[:22]: print("  KERNEL", z, flush = True)
q = [sys.modules.get("unsloth.kernels." + n) for n in ("nf4_generic_decode", "radeon_generic_decode", "gguf_lora_rows_hip", "nf4_lora_rows_hip", "rocm_skinny_linear")]
r["hook"] = [str({k: v for k, v in vars(x).items() if k.endswith("STATS")})[:300] if x else None for x in q]; r["ok"] = True; save(); print("TOKEN done", r["hook"], flush = True)
