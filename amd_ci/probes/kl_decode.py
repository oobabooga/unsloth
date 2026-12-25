"""Does generation see a young adapter? Logits of the real generate() (forced tokens) and of the training forward, bf16, against float32, for adapters of a given size. argv: OUT MODEL KIND(16bit|4bit)
share: part of the adapter's true effect on the logits that arrives (1.0 = all). KL in nats per token."""
import json, os, sys, time
if "--cpu" in sys.argv: import cpu_shim
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
import unsloth, torch
from unsloth import FastLanguageModel as FM
from transformers import LogitsProcessor
F = torch.nn.functional; out, name, kind = sys.argv[1:4]; CPU = "--cpu" in sys.argv; dev = "cpu" if CPU else "cuda"; NEW = 12 if CPU else 64; PRE = int(os.environ.get('PRE', 24))
res = {"ok": False, "model": name, "kind": kind, "card": "cpu" if CPU else torch.cuda.get_device_name(0), "cells": {}}; dump = lambda: json.dump(res, open(out, "w"), indent = 1)
TEXT = ["A farmer has 23 hens and each hen lays 5 eggs in a week. He sells the eggs in boxes of ten and keeps what is left for his family. To find how many boxes he fills in four weeks, first count the eggs of one week, then multiply by four and divide by ten. The answer tells him how many boxes he has to buy, and the rest is breakfast for the children on Sunday morning.",
        "The harbour was quiet when the first ferry left for the islands. Two fishermen repaired a net on the pier while a girl counted the boats that came back from the night. Later the wind turned, the water became rough and the captain decided to wait for an hour. Nobody complained, because the small cafe next to the ticket office had just opened its doors and smelled of coffee.",
        "To sort a list of numbers, a program can compare two neighbours and swap them when they stand in the wrong order. After one pass the largest number is at the end. The next pass can stop one place earlier. This method is easy to explain but slow for long lists, so most libraries use a mix of faster methods and only fall back to simple ones when a part of the list is short.",
        "Glaciers move slowly, often less than a metre per day, but over thousands of years they carve deep valleys into the rock. When the ice melts, it leaves lakes, long hills of gravel and single large stones that do not fit the ground around them. Scientists read these traces to learn how far the ice once reached and how warm or cold the climate was at that time in the past."]


def load(dtype):
    kw = {"use_gradient_checkpointing": True} if CPU else {}
    if kind == "fp8": kw["load_in_fp8"] = dtype is not torch.float32
    if kind == "gguf": kw.update(gguf_file = os.environ["GGUF_FILE"], gguf_packed = dtype is not torch.float32)   # the reference: the same file unpacked, float32
    m, t = FM.from_pretrained(name, max_seq_length = 256, load_in_4bit = kind == "4bit", dtype = dtype, **kw)
    m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = False, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]); return m, getattr(t, "tokenizer", t)


class Force(LogitsProcessor):
    def __init__(self, ids): self.ids, self.got = ids, []
    def __call__(self, input_ids, scores):
        self.got.append(scores.detach().float().cpu().clone()); s = torch.full_like(scores, float("-inf")); return s.scatter(1, self.ids[:, input_ids.shape[1]][:, None], 0.0)


def decode(m, ids, graphs = None):
    FM.for_inference(m); f = Force(ids)
    if graphs: os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = graphs
    with torch.no_grad(): o = m.generate(input_ids = ids[:, :PRE], attention_mask = torch.ones_like(ids[:, :PRE]), max_new_tokens = NEW, min_new_tokens = NEW, do_sample = False, logits_processor = [f], use_cache = True, pad_token_id = 0, eos_token_id = None)
    assert torch.equal(o[:, :PRE + NEW], ids[:, :PRE + NEW]), "tokens were not forced"; return torch.stack(f.got, 1)[:, 1:]   # the first comes from the prompt pass, not from one-token steps


def full(m, ids):
    FM.for_training(m)
    with torch.no_grad(): l = m(input_ids = ids[:, :PRE + NEW]).logits
    return l[:, PRE:PRE + NEW - 1].float().cpu()


refm, tok = load(torch.float32); m16, _ = load(None if not CPU else torch.bfloat16)
E = [tok(t + " " + TEXT[i - 1], add_special_tokens = False).input_ids[:PRE + NEW] for i, t in enumerate(TEXT)]; assert min(map(len, E)) == PRE + NEW, list(map(len, E)); IDS = torch.tensor(E, device = dev)
LO = lambda m: {n.replace(".default", ""): p for n, p in m.named_parameters() if "lora_" in n}
R, S = LO(refm), LO(m16); assert R.keys() == S.keys() and len(R) > 0
# the direction of a first training step: B = -gradient, per layer scaled to rel times the size of the weight
FM.for_training(refm); refm(input_ids = IDS, labels = IDS).loss.backward(); base = {}
import re
for n, mod in refm.named_modules():
    if hasattr(mod, "lora_A") and hasattr(mod, "base_layer"):
        w = mod.base_layer.weight
        if hasattr(w, "quant_state"):   # a dynamic 4-bit model keeps some layers in 16-bit
            import bitsandbytes as bnb; w = bnb.functional.dequantize_4bit(w.data, w.quant_state)
        k = n + ".lora_B.weight"; b = -R[k].grad.float(); d = (b @ R[n + ".lora_A.weight"].detach().float()).norm(); base[k] = b * (w.float().norm() / d.clamp_min(1e-30))


def set_lora(rel):
    with torch.no_grad():
        for k, p in R.items():
            v = base[k] * rel if k in base else p.detach().float()
            p.copy_(v); S[k].copy_(v.to(S[k]))


PLAIN = os.environ.get("UNSLOTH_DECODE_CUDA_GRAPHS")
kl = lambda a, b: (F.softmax(a.double(), -1) * (F.log_softmax(a.double(), -1) - F.log_softmax(b.double(), -1))).sum(-1).mean().item()
center = lambda x: x - x.mean(-1, keepdim = True)
for rows in (1, 4):
    G = [IDS[i:i + rows] for i in range(0, 4, rows)]; run = lambda f, m: torch.cat([f(m, g) for g in G])
    set_lora(0.0); r0, d0, t0 = run(full, refm), run(decode, m16), run(full, m16); g0 = run(lambda a, b: decode(a, b, "1"), m16); os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None) if PLAIN is None else os.environ.update(UNSLOTH_DECODE_CUDA_GRAPHS = PLAIN)
    res["cells"][f"rows {rows} base"] = c = {"kl_fp32_decode": kl(r0, d0), "kl_fp32_train": kl(r0, t0), "kl_train_decode": kl(t0, d0)}; print("KLD", name, kind, "rows", rows, "no adapter", {k: f"{v:.2e}" for k, v in c.items()}, flush = True)
    for rel in (2e-4, 1e-3, 1e-2):
        set_lora(rel); r, d, t = run(full, refm), run(decode, m16), run(full, m16); dg = run(lambda a, b: decode(a, b, "1"), m16); os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None) if PLAIN is None else os.environ.update(UNSLOTH_DECODE_CUDA_GRAPHS = PLAIN); e = center((r - r0).double()); sh = lambda x: ((center(x.double()) * e).sum() / (e * e).sum()).item()
        res["cells"][f"rows {rows} {rel}"] = c = {"share_decode": sh(d - d0), "share_graph": sh(dg - g0), "kl_train_graph": kl(t, dg), "share_train": sh(t - t0), "kl_adapter_vs_base_fp32": kl(r, r0), "kl_fp32_decode": kl(r, d), "kl_fp32_train": kl(r, t), "kl_train_decode": kl(t, d)}
        print("KLD", name, kind, "rows", rows, "adapter", rel, {k: (round(v, 3) if "share" in k else f"{v:.2e}") for k, v in c.items()}, flush = True); dump()
if not CPU:   # time per token of a plain greedy generate, eager and with decode graphs
    FM.for_inference(m16); T = {}
    for rows in (1, 4, 8):
        TI = IDS.repeat(2, 1)[:rows, :PRE]
        for rnd in range(5):
            for g in ("0", "1") if rnd % 2 else ("1", "0"):
                os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = g; torch.cuda.synchronize(); s = time.perf_counter()
                with torch.no_grad(): m16.generate(input_ids = TI, attention_mask = torch.ones_like(TI), max_new_tokens = 128, min_new_tokens = 128, do_sample = False, pad_token_id = 0, eos_token_id = None)
                torch.cuda.synchronize(); T.setdefault(f"rows {rows} graphs {g}", []).append((time.perf_counter() - s) / 128 * 1e3)
    res["ms_per_token"] = {k: round(sorted(v[1:])[len(v[1:]) // 2], 3) for k, v in T.items()}; print("KLD ms per token", name, kind, res["ms_per_token"], flush = True)
x = sys.modules.get("unsloth.kernels.nf4_lora_rows_hip"); res["one_launch"] = dict(x.STATS) if x else None; x = sys.modules.get("unsloth.kernels.rocm_skinny_linear"); res["skinny"] = dict(x.STATS) if x and hasattr(x, "STATS") else None
res["ok"] = True; dump(); print("KLD done", res["one_launch"], res["skinny"], flush = True); os._exit(0)
