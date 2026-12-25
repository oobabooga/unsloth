"""Where does the first wrong number of a backward pass come from? repeat_grads.py's setup (one batch, learning rate 0) with checks between loss and last layer. argv: OUT KIND STEPS [--cpu]; env GC=unsloth|1|0"""
import json, os, sys, time
if "--cpu" in sys.argv: import cpu_shim
import unsloth, torch
from unsloth import FastLanguageModel as FM
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer
out, kind, steps = sys.argv[1], sys.argv[2], int(sys.argv[3]); CPU = "--cpu" in sys.argv; gc_ = {"1": True, "0": False}.get(os.environ.get("GC", ""), "unsloth")
name = {"gguf": "unsloth/Qwen3-0.6B-GGUF", "4bit": "unsloth/Qwen3-0.6B-unsloth-bnb-4bit", "16bit": "unsloth/Qwen3-0.6B"}[kind] if not CPU else os.environ["TINY"]
kw = {"gguf_file": "Qwen3-0.6B-Q4_K_M.gguf", "gguf_packed": True} if kind == "gguf" else {}
if CPU: kw["use_gradient_checkpointing"] = True; gc_ = True
m, t = FM.from_pretrained(name, max_seq_length = 1024, load_in_4bit = kind == "4bit", dtype = torch.bfloat16 if CPU else None, **kw)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, lora_dropout = 0, random_state = 3407, use_gradient_checkpointing = gc_, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
g = torch.Generator().manual_seed(1)
with torch.no_grad():
    for n, p in m.named_parameters():
        if "lora_B" in n: p.copy_(torch.randn(p.shape, generator = g) * 1e-3)
W = "the model reads a row of text and learns which word comes after each other one while the cards train it on questions about numbers farms boats and long roads".split()
text = " ".join(W[int(i)] for i in torch.randint(0, len(W), (40 if CPU else 370,), generator = g)); P = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
core = m.base_model.model.model; L = len(core.layers); ref, seen, events, firsts = {}, {}, [], []
AFTER = os.environ.get("AFTER", "")
def between():   # after the loss' gradient, before the norm's backward
    if AFTER == "sync": torch.cuda.synchronize()
    elif AFTER == "event": e = torch.cuda.Event(); e.record(); e.wait()
    elif AFTER == "tiny": torch.zeros(1, device = "cuda").add_(1)
def see(k, x): seen[k] = x.detach()
def norm_hook(mod, a, o):
    if o.requires_grad: see("norm_out", o); o.register_hook(lambda g_: (see("grad_norm_out", g_), between())[0])
def layer_hook(mod, a, o):
    x = o[0] if isinstance(o, tuple) else o
    if x.requires_grad and torch.is_grad_enabled(): see("last_out_recomputed", x); x.register_hook(lambda g_: see("grad_last_out", g_))
core.norm.register_forward_hook(norm_hook); core.layers[L - 1].register_forward_hook(layer_hook)
def where(x, r):   # which elements, as positions in the memory of the tensor
    d = (x.reshape(-1) != r.reshape(-1)) | (x.reshape(-1).isnan() != r.reshape(-1).isnan()); i = d.nonzero().flatten(); b = x.element_size()
    if not len(i): return None
    j = i.tolist() if len(i) < 4097 else i[:4097].tolist(); v = x.reshape(-1)[i[:6]].tolist(); w = r.reshape(-1)[i[:6]].tolist()
    return {"wrong": len(i), "of": x.numel(), "first_byte": j[0] * b, "last_byte": int(i[-1]) * b, "ptr": x.data_ptr() % (1 << 21), "rows": sorted(set((i // x.shape[-1]).tolist()))[:80], "cols": len({q % x.shape[-1] for q in j}), "first": j[:12], "got": v, "right": w}
class C(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, **_):
        now = dict(seen, **{n: p.grad for n, p in P if f"layers.{L - 1}." in n or f"layers.{L // 2}." in n or "layers.0." in n}); seen.clear()
        if not ref:
            firsts.append({k: v.detach().clone() for k, v in now.items()})
            if len(firsts) == 7: ref.update({k: max((f[k] for f in firsts), key = lambda t_: sum(torch.equal(t_, f[k]) for f in firsts)) for k in firsts[0]}); firsts.clear(); print("TOP watched", len(ref), [k for k in ref if "." not in k], flush = True)
            for _, p in P: p.grad = torch.nan_to_num(p.grad, 0, 0, 0).clamp_(-1, 1)
            return
        bad = {k: where(v, ref[k]) for k, v in now.items() if not torch.equal(v, ref[k])}
        if bad:
            e = {"step": state.global_step, "top": {k: bad[k] for k in ("norm_out", "grad_norm_out", "last_out_recomputed", "grad_last_out") if k in bad}, "params": {k.split("layers.")[1].replace(".default.weight", ""): v["wrong"] for k, v in bad.items() if "layers." in k}}
            events.append(e); len(events) < 25 and print("TOP off", json.dumps(e)[:1500], flush = True)
        for k, p in P: p.grad = torch.nan_to_num(p.grad, 0, 0, 0).clamp_(-1, 1)   # one wrong step must not poison the optimizer
        ok = all(torch.isfinite(p).all() for _, p in P[:4]); ok or (_ for _ in ()).throw(SystemExit("weights lost"))
a = dict(output_dir = out + "_t", per_device_train_batch_size = 4, max_steps = steps, learning_rate = 0.0, weight_decay = 0.0, max_grad_norm = 0.0, logging_steps = 50, report_to = "none", save_strategy = "no", optim = "sgd", warmup_steps = 0, dataset_text_field = "text", max_length = 1024, seed = 1)
tr = SFTTrainer(model = m, processing_class = t, train_dataset = Dataset.from_list([{"text": text}] * (4 * steps)), args = SFTConfig(**a), callbacks = [C()]); s = time.time(); tr.train()
import collections; f = collections.Counter(next((k for k in ("norm_out", "grad_norm_out", "last_out_recomputed", "grad_last_out") if k in e["top"]), "inside a layer") for e in events)
json.dump({"ok": True, "kind": kind, "gc": str(gc_), "steps": steps, "events": events}, open(out, "w"), indent = 1); print("TOP", kind, "gc", gc_, "after", AFTER or "-", {k: v for k, v in os.environ.items() if k.startswith(("HIP_", "HSA_ENABLE", "UNSLOTH_R"))}, "steps", steps, "wrong steps", len(events), "first wrong tensor", dict(f), round(time.time() - s, 1), "s", flush = True)
