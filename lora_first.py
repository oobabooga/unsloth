"""LoRA before the one rounding on PEFT's forward (vision models, FastModel): step time, peak memory and a short vision SFT, off against new.
  python lora_first.py time 4bit|bf16 [dropout]     one process, off / new blocks in turn (off = UNSLOTH_LORA_FIRST_PEFT=0)
  python lora_first.py sft 4bit SEED                off then new, held-out loss
TINY=repo runs it small on a CPU."""
import json, os, statistics as st, sys, time
TINY = os.environ.get("TINY"); REPO = TINY or "unsloth/Qwen3-VL-2B-Instruct"; STEPS = int(os.environ.get("STEPS", 3 if TINY else 120)); HELD = 4 if TINY else 200
def out(tag, **k): print(tag, json.dumps(k), flush=True)
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from unsloth.kernels import fast_lora as FL
import torch, unsloth, unsloth_zoo
DEV = "cuda" if torch.cuda.is_available() else "cpu"; assert DEV == "cuda" or TINY, "no GPU"; DT = torch.bfloat16


def switch(model, on):
    os.environ["UNSLOTH_LORA_FIRST_PEFT"] = "1" if on else "0"
    return FL.enable_lora_first_peft_forward(model)


def build(bits, seed=0, dropout=0.0):
    model, tok = FastVisionModel.from_pretrained(REPO, load_in_4bit=bits == "4bit", dtype=DT, max_seq_length=2048, use_gradient_checkpointing="unsloth")
    model = FastVisionModel.get_peft_model(model, finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True, finetune_mlp_modules=True, r=16, lora_alpha=16, lora_dropout=dropout, bias="none", random_state=seed)
    FastVisionModel.for_training(model); return model, tok


def rows(split):
    from datasets import load_dataset
    d = load_dataset("unsloth/LaTeX_OCR", split=split)
    return [{"messages": [{"role": "user", "content": [{"type": "text", "text": "Write the LaTeX representation for this image."}, {"type": "image", "image": r["image"]}]}, {"role": "assistant", "content": [{"type": "text", "text": r["text"]}]}]} for r in d]


def move(b): return {k: (v.to(DEV) if hasattr(v, "to") else v) for k, v in b.items()}


# The vision attention reads the image lengths back from the card (`lengths.tolist()`, three times per attention call): each read
# waits until the card has done everything queued. NOSYNC answers a repeated read of the same lengths from memory: the batch
# never changes here, and a read that would answer differently from the first one ends the run while it learns.
class NoSync:
    def __init__(self): self.seen, self.on, self.saved = {}, False, 0
    def install(self):
        real = torch.Tensor.tolist
        def tolist(t):
            if not (t.is_cuda and t.dim() == 1 and any("Vision" in f.f_code.co_name for f in (sys._getframe(1), sys._getframe(2)))): return real(t)
            q = (t.numel(), t.dtype)
            if self.on and q in self.seen: self.saved += 1; return list(self.seen[q])
            v = real(t); assert self.seen.setdefault(q, tuple(v)) == tuple(v), "two different lists of one size"; return v
        torch.Tensor.tolist = tolist


def timing(bits, dropout):
    model, tok = build(bits, dropout=dropout); coll = UnslothVisionDataCollator(model, tok); data = rows("test[:64]")
    img = move(coll(data[: 2 if TINY else 8])); n = 32 if TINY else 1024; ids = torch.randint(1000, 1100 if TINY else 9000, (2, n), device=DEV)
    batches = {"images": img, "text 2x%d" % n: dict(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids))}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5); sync = torch.cuda.synchronize if DEV == "cuda" else (lambda: None)
    def arm(name):
        switch(model, name != "off")
    def step(b):
        sync(); t = time.perf_counter()
        with torch.autocast(DEV, DT): loss = model(**b).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); sync(); return time.perf_counter() - t, loss.detach()
    out("TIME_SETUP", bits=bits, dropout=dropout, marked=switch(model, True), images_shape=list(img["input_ids"].shape), torch=torch.__version__, card=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu")
    for shape, b in batches.items():
        T = {}; M = {}; F = {}; Lo = {}
        for name in ("off", "new"):  # warm: compile, allocator
            arm(name); [step(b) for _ in range(1 if TINY else 8)]
        order = ["off", "off2", "new", "new", "off2", "off"] * (1 if TINY else 3)  # off2 = the same as off: the A/A noise
        for name in order:
            arm("off" if name == "off2" else name); FL.LORA_FIRST_PEFT_STATS.clear(); step(b)
            if DEV == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            got = [step(b) for _ in range(2 if TINY else 6)]; T.setdefault(name, []).append(st.median(t for t, _ in got)); Lo[name] = float(got[0][1]); F[name] = dict(FL.LORA_FIRST_PEFT_STATS)
            if DEV == "cuda": M.setdefault(name, []).append((torch.cuda.max_memory_allocated() >> 20, torch.cuda.max_memory_reserved() >> 20))
        for name in T: out("TIME", bits=bits, dropout=dropout, batch=shape, arm=name, ms=round(1e3 * st.median(T[name]), 2), blocks=[round(1e3 * t, 2) for t in T[name]], vs_off=round(st.median(T[name]) / st.median(T["off"] + T["off2"]), 4), peak_mib=sorted(set(M.get(name, []))), loss=Lo[name], calls=F[name])
    out("TIME_OK", bits=bits, dropout=dropout, frames=dict(torch._dynamo.utils.counters["stats"]))


def heldout(model, coll, data):
    model.eval(); tot = cnt = 0.0
    with torch.no_grad(), torch.autocast(DEV, DT):
        for i in range(0, len(data), 4):
            b = move(coll(data[i : i + 4])); b.pop("num_items_in_batch", None); lab = b.pop("labels"); lg = model(**b).logits[:, :-1].float(); y = lab[:, 1:]
            tot += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="sum").item(); cnt += (y != -100).sum().item()
    model.train(); return tot / cnt


def sft(bits, seed):
    import gc
    from datasets import Dataset  # noqa: F401
    from trl import SFTConfig, SFTTrainer
    train, held = rows("train[:%d]" % (8 if TINY else 3000)), rows("test[:%d]" % HELD); res = {}
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    for arm in (("new", "off") if os.environ.get("NEW_FIRST") == "1" else ("off", "new")):
        torch.manual_seed(seed); model, tok = build(bits, seed); coll = UnslothVisionDataCollator(model, tok); on = arm == "new"; marked = switch(model, on)
        r = dict(before=heldout(model, coll, held)); FL.LORA_FIRST_PEFT_STATS.clear()
        cfg = SFTConfig(per_device_train_batch_size=2, gradient_accumulation_steps=2, warmup_steps=5, max_steps=STEPS, learning_rate=2e-4, logging_steps=10, optim="adamw_torch", weight_decay=0.001, lr_scheduler_type="linear", seed=seed, data_seed=seed, output_dir="run_%s_%d" % (arm, seed), report_to="none", save_strategy="no", remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}, max_length=2048, bf16=DEV == "cuda", fp16=False)
        tr = SFTTrainer(model=model, processing_class=tok, data_collator=coll, train_dataset=train, args=cfg); s = tr.train(); r["train_loss"] = s.training_loss; r["train_s"] = round(s.metrics["train_runtime"], 1); r["calls"] = dict(FL.LORA_FIRST_PEFT_STATS)
        # THE number, fixed before the run: held-out loss of the trained adapter, both arms read with the same forward (new order, one rounding). own = read with the arm's own forward.
        FastVisionModel.for_training(model); switch(model, on); r["own"] = heldout(model, coll, held); switch(model, True); r["heldout"] = heldout(model, coll, held); res[arm] = r; out("SFT", bits=bits, seed=seed, arm=arm, marked=marked, **r)
        del tr, model, tok, coll; gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None
    out("SFT_PAIR", bits=bits, seed=seed, new_minus_off=round(res["new"]["heldout"] - res["off"]["heldout"], 5), own_new_minus_off=round(res["new"]["own"] - res["off"]["own"], 5))


out("TREES", unsloth=os.path.dirname(unsloth.__file__), zoo=os.path.dirname(unsloth_zoo.__file__), hook4bit="_unsloth_fused_lora_forward" in open(os.path.join(os.path.dirname(unsloth_zoo.__file__), "compiler.py")).read() and '("Linear", "Linear4bit")' in open(os.path.join(os.path.dirname(unsloth_zoo.__file__), "compiler.py")).read())
a = sys.argv
if a[1] == "time": timing(a[2], 0.05 if "dropout" in a else 0.0)
else: sft(a[2], int(a[3]))
