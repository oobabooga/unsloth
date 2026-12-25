"""What decode graphs keep when batch and prompt length change. argv: OUT MODEL KIND ROUNDS [mixed|grpo]: mixed = batch, prompt and answer length change; grpo = 4 rows, the prompt length changes, a training step after every call. UNSLOTH_DECODE_CUDA_GRAPHS=1|0 picks the route.
Every 5 rounds: allocated memory, the same after gc.collect(), live tensors by shape, live bytes per allocator pool; at the end after release()."""
import collections, gc, json, os, random, sys, unsloth, torch
from unsloth import FastLanguageModel as FM
out, name, kind, rounds = sys.argv[1:5]; GRPO = sys.argv[5:] == ["grpo"]; r = {"ok": False, "marks": [], "trees": [unsloth.__file__, sys.modules["unsloth_zoo"].__file__, torch.__version__], "graphs": os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS"), "card": torch.cuda.get_device_name(0)}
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


P = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr = 1e-5); last = None; res = lambda: round(torch.cuda.memory_reserved() / 2**20)
for i in range(int(rounds)):
    B, L, new = (4, rng.randint(40, 400), 150) if GRPO else (rng.choice((1, 2, 3, 4, 8)), rng.randint(20, 300), rng.choice((32, 64, 150))); x = torch.randint(100, 9000, (B, L), device = "cuda")
    with torch.no_grad(): m.generate(input_ids = x, attention_mask = torch.ones_like(x), max_new_tokens = new, min_new_tokens = new, do_sample = False, use_cache = True, pad_token_id = 0, eos_token_id = None)
    if GRPO: FM.for_training(m); m(input_ids = x, attention_mask = torch.ones_like(x), labels = x).loss.backward(); opt.step(); opt.zero_grad(set_to_none = True); FM.for_inference(m)
    del x
    f_, t_ = torch.cuda.mem_get_info(); r.setdefault("mb", []).append((mb(), res(), (t_ - f_) >> 20))
    if i % 10 == 9 or i == 0:
        a = mb(); l0 = live(); gc.collect(); b = mb(); l = live(); p = pools(); d = l - (last or collections.Counter()); last = l
        st = [{k: v for k, v in G.stats(q).items() if isinstance(v, (int, float, str, type(None)))} for q in m.modules() if "_unsloth_decode_graph" in str(list(q.__dict__))][:1] if G else None
        q = {"round": i, "rows": B, "mb": a, "after_gc": b, "live_tensors_mb": round(sum(l.values()) / 2**20, 1), "live_before_gc_mb": round(sum(l0.values()) / 2**20, 1), "pools": p[0], "n_pools": p[1], "grew": [(k, round(v / 2**20, 1)) for k, v in d.most_common(5)], "stats": st, "reserved": res(), "card_used": r["mb"][-1][2], "claimed_streams": len(G._CLAIMS) if G else None, "graphs_kept": sum(len(s.graphs) for s in G._states(m)) if G else None}; r["marks"].append(q); print("LEAK", json.dumps(q, default = str)[:900], flush = True); json.dump(r, open(out, "w"), indent = 1, default = str)
if G:
    for q in m.modules():
        try: G.release(q)
        except Exception as e: print("release", e); break
gc.collect(); r["after_release"] = [mb(), pools()]; clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
if clear: clear(); gc.collect(); r["after_workspace_clear"] = [mb(), pools()]; print("LEAK cleared", r["after_workspace_clear"])
torch.cuda.empty_cache(); r["end"] = [mb(), res()]; r["ok"] = True; json.dump(r, open(out, "w"), indent = 1, default = str); print("LEAK done", r["after_release"], flush = True); os._exit(0)
