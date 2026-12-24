"""What decode graphs keep when batch and prompt length change. argv: OUT MODEL KIND ROUNDS. UNSLOTH_DECODE_CUDA_GRAPHS=1|0 picks the route.
Every 5 rounds: allocated memory, the same after gc.collect(), live tensors by shape, live bytes per allocator pool; at the end after release()."""
import collections, gc, json, os, random, sys, unsloth, torch
from unsloth import FastLanguageModel as FM
out, name, kind, rounds = sys.argv[1:5]; r = {"ok": False, "marks": [], "graphs": os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS"), "card": torch.cuda.get_device_name(0)}
m, t = FM.from_pretrained(name, max_seq_length = 1024, load_in_4bit = kind == "4bit", dtype = None)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
FM.for_inference(m); rng = random.Random(5); mb = lambda: round(torch.cuda.memory_allocated() / 2**20, 1); G = sys.modules.get("unsloth.models._decode_graphs")


def live():
    seen, by = set(), collections.Counter()
    for o in gc.get_objects():
        try:
            if type(o).__module__.startswith("torch") and isinstance(o, torch.Tensor) or type(o) is torch.Tensor or type(o) is torch.nn.Parameter:
                if o.is_cuda:
                    s = o.untyped_storage()
                    if s.data_ptr() not in seen: seen.add(s.data_ptr()); by[f"{tuple(o.shape)} {str(o.dtype)[6:]}"] += s.nbytes()
        except Exception: pass
    return by


def pools():
    c = collections.Counter(); n = collections.Counter()
    for seg in torch.cuda.memory._snapshot()["segments"]:
        for b in seg["blocks"]:
            if b["state"] == "active_allocated": c[str(seg.get("segment_pool_id"))] += b["size"]; n[str(seg.get("segment_pool_id"))] += 1
    return {k: [round(v / 2**20, 1), n[k]] for k, v in c.most_common(8)}, len(c)


last = None
for i in range(int(rounds)):
    B, L, new = rng.choice((1, 2, 3, 4, 8)), rng.randint(20, 300), rng.choice((32, 64, 150)); x = torch.randint(100, 9000, (B, L), device = "cuda")
    with torch.no_grad(): m.generate(input_ids = x, attention_mask = torch.ones_like(x), max_new_tokens = new, min_new_tokens = new, do_sample = False, use_cache = True, pad_token_id = 0, eos_token_id = None)
    del x
    if i % 5 == 4 or i == 0:
        a = mb(); l0 = live(); gc.collect(); b = mb(); l = live(); p = pools(); d = l - (last or collections.Counter()); last = l
        st = [{k: v for k, v in G.stats(q).items() if isinstance(v, (int, float, str, type(None)))} for q in m.modules() if "_unsloth_decode_graph" in str(list(q.__dict__))][:1] if G else None
        q = {"round": i, "rows": B, "mb": a, "after_gc": b, "live_tensors_mb": round(sum(l.values()) / 2**20, 1), "live_before_gc_mb": round(sum(l0.values()) / 2**20, 1), "pools": p[0], "n_pools": p[1], "grew": [(k, round(v / 2**20, 1)) for k, v in d.most_common(5)], "stats": st}; r["marks"].append(q); print("LEAK", json.dumps(q, default = str)[:900], flush = True); json.dump(r, open(out, "w"), indent = 1, default = str)
if G:
    for q in m.modules():
        try: G.release(q)
        except Exception as e: print("release", e); break
gc.collect(); r["after_release"] = [mb(), pools()]; torch.cuda.empty_cache(); r["ok"] = True; json.dump(r, open(out, "w"), indent = 1, default = str); print("LEAK done", r["after_release"], flush = True); os._exit(0)
