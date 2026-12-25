"""Decode graphs against the eager route over many rounds with changing batch, prompt length and adapter. argv: OUT MODEL KIND ROUNDS [--cpu]
Every round: greedy tokens eager; the same free with graphs; logits with graphs on the eager tokens; memory. A short training step every fifth round."""
import json, os, random, sys, time
if "--cpu" in sys.argv: import cpu_shim
import unsloth, torch
from unsloth import FastLanguageModel as FM
from transformers import LogitsProcessor
out, name, kind, rounds = sys.argv[1:5]; CPU = "--cpu" in sys.argv; dev = "cpu" if CPU else "cuda"; F = torch.nn.functional
r = {"ok": False, "rounds": []}; m, t = FM.from_pretrained(name, max_seq_length = 1024, load_in_4bit = kind == "4bit", **({"gguf_file": os.environ["GGUF_FILE"], "gguf_packed": True} if kind == "gguf" else {"load_in_fp8": True} if kind == "fp8" else {}), dtype = torch.bfloat16 if CPU else None, **({"use_gradient_checkpointing": True} if CPU else {}))
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = True if CPU else "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]); t = getattr(t, "tokenizer", t)
P = [p for n, p in m.named_parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr = 2e-4); rng = random.Random(5); sync = (lambda: None) if CPU else torch.cuda.synchronize; mem = lambda: 0 if CPU else torch.cuda.memory_allocated() >> 20
W = "the model reads a row of text and learns which word comes after each other one while the cards train it on questions about numbers farms boats and long roads".split()


class Rec(LogitsProcessor):
    def __init__(self, ids = None): self.ids, self.got = ids, []
    def __call__(self, i, s):
        self.got.append(s.detach().float().cpu().clone())
        return s if self.ids is None else torch.full_like(s, float("-inf")).scatter(1, self.ids[:, i.shape[1]][:, None], 0.0)


def gen(x, a, new, graphs, rec = None):
    os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = graphs; sync(); s = time.perf_counter()
    with torch.no_grad(): o = m.generate(input_ids = x, attention_mask = a, max_new_tokens = new, min_new_tokens = new, do_sample = False, use_cache = True, pad_token_id = 0, eos_token_id = None, logits_processor = [rec] if rec else None)
    sync(); return o, time.perf_counter() - s


for i in range(int(rounds)):
    B, L, new = rng.choice((1, 2, 3, 4, 8)), rng.randint(8, 24 if CPU else 300), 8 if CPU else rng.choice((32, 64, 150)); ids = [t(" ".join(rng.choice(W) for _ in range(rng.randint(max(4, L // 2), L))), add_special_tokens = False).input_ids for _ in range(B)]; w = max(map(len, ids))
    x = torch.tensor([[0] * (w - len(q)) + q for q in ids], device = dev); a = torch.tensor([[0] * (w - len(q)) + [1] * len(q) for q in ids], device = dev)
    if i % 5 == 4:
        FM.for_training(m); m(input_ids = x, attention_mask = a, labels = x).loss.backward(); opt.step(); opt.zero_grad()
    g = os.environ.get("LONG_GRAPHS", "1"); FM.for_inference(m); e = Rec(); o0, s0 = gen(x, a, new, "0", e); o1, s1 = gen(x, a, new, g); f = Rec(o0); _, _ = gen(x, a, new, g, f)   # LONG_GRAPHS=0: the same rounds without graphs, for the memory
    A, G = torch.stack(e.got, 1).double(), torch.stack(f.got, 1).double(); kl = (F.softmax(A, -1) * (F.log_softmax(A, -1) - F.log_softmax(G, -1))).sum(-1)
    row = {"rows": B, "prompt": w, "new": new, "eager_s": round(s0, 3), "graph_s": round(s1, 3), "same_tokens": round((o0 == o1)[:, w:].float().mean().item(), 4), "first_same": bool((o0[:, w] == o1[:, w]).all()), "top1": round((A.argmax(-1) == G.argmax(-1)).float().mean().item(), 5), "kl_mean": kl.mean().item(), "kl_max": kl.max().item(), "max_logit_diff": (A - G).abs().max().item(), "mb": mem(), "reserved_mb": 0 if CPU else torch.cuda.memory_reserved() >> 20}
    r["rounds"].append(row); json.dump(r, open(out, "w"), indent = 1); print("LONG", i, row, flush = True)
q = r["rounds"]; r["ok"] = True; g = sys.modules.get("unsloth.models._decode_graphs"); r["graph_stats"] = {k: str(v)[:300] for k, v in vars(g).items() if k.isupper() and "STAT" in k} if g else None
print("LONG done top1 min", min(z["top1"] for z in q), "kl mean", sum(z["kl_mean"] for z in q) / len(q), "worst", max(z["kl_max"] for z in q), "eager s", round(sum(z["eager_s"] for z in q), 2), "graph s", round(sum(z["graph_s"] for z in q), 2), "MB first/last", q[0]["mb"], q[-1]["mb"], "largest", max(z["mb"] for z in q), "reserved", max(z["reserved_mb"] for z in q), r["graph_stats"]); json.dump(r, open(out, "w"), indent = 1); os._exit(0)
