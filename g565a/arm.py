"""G565a arm: Qwen4 MoE (qwen4_moe) LoRA SFT through Unsloth the way a user calls it.

load (FastModel / FastLanguageModel / FastVisionModel) -> patch census -> LoRA -> N SFT steps (TRL SFTTrainer, text or
vision) -> greedy generate -> reference logits -> adapter save -> [merge] -> [LoRA GGUF]. Writes <out>/result.json
after every phase.
"""
import argparse, hashlib, json, os, sys, time, traceback

os.environ.setdefault("UNSLOTH_DISABLE_AUTO_UPDATES", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--api", choices=["fm", "flm", "fvm"], default="fm")
ap.add_argument("--task", choices=["text", "vision"], default="text")
ap.add_argument("--load", choices=["4bit", "16bit"], default="4bit")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--ga", type=int, default=4)
ap.add_argument("--rows", type=int, default=200)
ap.add_argument("--data", default="synthetic", help="synthetic | finetome | latex_ocr")
ap.add_argument("--targets", default="", help="comma list; empty = API default")
ap.add_argument("--optim", default="adamw_8bit")
ap.add_argument("--packing", action="store_true")
ap.add_argument("--trust-remote-code", action="store_true")
ap.add_argument("--merge", action="store_true")
ap.add_argument("--gguf", action="store_true")
ap.add_argument("--no-save", action="store_true")
ap.add_argument("--gc", default="unsloth", help="unsloth | true | false")
ap.add_argument("--pad-to", type=int, default=0, help="pad every micro-batch to this multiple (fixed length)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
T0 = time.time()
RES = {"name": args.name, "args": vars(args), "status": "STARTED", "phases": {},
       "env": {k: v for k, v in os.environ.items() if k.startswith("UNSLOTH_")}}
GB = 2**30


def log(*a):
    print(f"[{args.name} {time.time() - T0:6.0f}s]", *a, flush=True)


def dump():
    json.dump(RES, open(os.path.join(args.out, "result.json"), "w"), indent=1, default=str)


def phase(name, fn):
    t = time.time()
    try:
        out = fn()
        RES["phases"][name] = {"ok": True, "s": round(time.time() - t, 1)}
        return out
    except Exception as e:
        tb = traceback.format_exc()
        with open(os.path.join(args.out, f"error_{name}.txt"), "w") as f:
            f.write(f"{type(e).__name__}: {e}\n{tb}")
        log(f"PHASE {name} FAILED: {type(e).__name__}: {e}\n{tb[-3000:]}")
        RES["phases"][name] = {"ok": False, "s": round(time.time() - t, 1), "error": f"{type(e).__name__}: {str(e)[:600]}",
                               "tb": tb[-2500:]}
        dump()
        raise


import torch  # noqa: E402
if os.environ.get("G565A_CKPT_DEBUG") == "1":
    torch.utils.checkpoint.set_checkpoint_debug_enabled(True)

PEAK = {"rss": 0}


def mem(tag):
    import resource
    RES.setdefault("mem", {})[tag] = {
        "alloc_gb": round(torch.cuda.memory_allocated() / GB, 2),
        "max_alloc_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 2),
        "ru_maxrss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}
    log("MEM", tag, RES["mem"][tag]); dump()


def sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    except Exception:
        return None


# ------------------------------------------------------------------ import
def do_import():
    import unsloth  # noqa: F401
    import unsloth_zoo, transformers, trl, peft
    from unsloth import FastModel, FastLanguageModel, FastVisionModel  # noqa: F401
    zd = os.path.dirname(unsloth_zoo.__file__); ud = os.path.dirname(unsloth.__file__)
    RES["versions"] = {"unsloth": unsloth.__version__, "unsloth_file": unsloth.__file__, "zoo": unsloth_zoo.__version__,
                       "zoo_file": unsloth_zoo.__file__, "transformers": transformers.__version__,
                       "transformers_file": transformers.__file__, "trl": trl.__version__, "peft": peft.__version__,
                       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                       "sha": {"zoo/qwen4_exp.py": sha(f"{zd}/temporary_patches/qwen4_exp.py"),
                               "zoo/peft_utils.py": sha(f"{zd}/peft_utils.py"),
                               "unsloth/models/loader.py": sha(f"{ud}/models/loader.py"),
                               "unsloth/models/vision.py": sha(f"{ud}/models/vision.py"),
                               "unsloth/trainer.py": sha(f"{ud}/trainer.py"), "unsloth/save.py": sha(f"{ud}/save.py")}}
    log("VERSIONS", json.dumps(RES["versions"]))


phase("import", do_import)
from unsloth import FastModel, FastLanguageModel, FastVisionModel  # noqa: E402

API = {"fm": FastModel, "flm": FastLanguageModel, "fvm": FastVisionModel}[args.api]


# ------------------------------------------------------------------ load
def do_load():
    kw = dict(max_seq_length=args.seq, load_in_4bit=args.load == "4bit")
    if args.load == "16bit":
        kw["load_in_16bit"] = True
    if args.trust_remote_code:
        kw["trust_remote_code"] = True
    torch.cuda.reset_peak_memory_stats()
    model, tok = API.from_pretrained(args.model, **kw)
    return model, tok


model, tok = phase("load", do_load)
mem("after_load")
inner_tok = getattr(tok, "tokenizer", tok)


def census():
    import transformers.models.qwen4_moe.modeling_qwen4_moe as M
    c = {"model_class": type(model).__name__, "tok_class": type(tok).__name__, "inner_tok_class": type(inner_tok).__name__,
         "chat_template": bool(getattr(tok, "chat_template", None) or getattr(inner_tok, "chat_template", None)),
         "len_tok": len(inner_tok), "dtype": str(getattr(model, "dtype", None))}
    for cls in ("Qwen4MoeTextQSAIndexer", "Qwen4MoeTextAttention", "Qwen4MoeTextPLELayer", "Qwen4MoeTextExperts",
                "Qwen4MoeTextSparseMoeBlock"):
        f = getattr(getattr(M, cls), "forward")
        c[f"fwd_{cls}"] = f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', '?')}"
    tables = [f"{n}:{type(m).__name__}" for n, m in model.named_modules() if n.endswith("ngram_embedding")]
    c["ngram_tables"] = tables[:4]
    n4 = sum(1 for _, m in model.named_modules() if type(m).__name__ == "Linear4bit")
    c["linear4bit"] = n4
    exp = [(n, tuple(p.shape), str(p.dtype)) for n, p in model.named_parameters() if n.endswith("experts.gate_up_proj")][:1]
    c["experts_param"] = exp
    RES["census"] = c; log("CENSUS", json.dumps(c)); dump()


phase("census", census)
if not RES["census"]["chat_template"]:
    # Repo's root tokenizer is the tiktoken remote-code one; Jinja template lives in tokenizer-compat/.
    log("NO CHAT TEMPLATE on the loaded tokenizer: using tokenizer-compat/chat_template.jinja for the data")
    if os.path.isdir(args.model):
        tpl = open(os.path.join(args.model, "tokenizer-compat", "chat_template.jinja")).read()
    else:
        from huggingface_hub import hf_hub_download
        tpl = open(hf_hub_download(args.model, "tokenizer-compat/chat_template.jinja")).read()
    inner_tok.chat_template = tpl
    if tok is not inner_tok:
        tok.chat_template = tpl
    RES["fallback_template"] = True


# ------------------------------------------------------------------ LoRA
def do_lora():
    kw = dict(r=args.r, lora_alpha=args.r, lora_dropout=0, bias="none", random_state=3407,
              use_gradient_checkpointing={"unsloth": "unsloth", "true": True, "false": False}[args.gc])
    if args.targets:
        kw["target_modules"] = args.targets.split(",")
    if args.api == "flm" and not args.targets:
        kw["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if args.api in ("fm", "fvm"):
        kw.update(finetune_vision_layers=args.task == "vision", finetune_language_layers=True,
                  finetune_attention_modules=True, finetune_mlp_modules=True)
    m = API.get_peft_model(model, **kw)
    names = [n for n, _ in m.named_modules() if n.endswith(".lora_A")]
    pnames = [n for n, _ in m.named_parameters() if "lora" in n]
    kinds = {}
    for n in names + [p for p in pnames if "experts" in p]:
        for k in ("experts", "shared_expert", "indexer", "linear_attn", "self_attn", "ple", "hyper_connection", "visual",
                  "lm_head"):
            if k in n:
                kinds[k] = kinds.get(k, 0) + 1; break
        else:
            kinds["other"] = kinds.get("other", 0) + 1
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    RES["lora"] = {"modules": len(names), "kinds": kinds, "trainable": tr, "sample": names[:6],
                   "expert_params": [p for p in pnames if "experts" in p][:4]}
    log("LORA", json.dumps(RES["lora"])); dump()
    return m


model = phase("lora", do_lora)
mem("after_lora")


# ------------------------------------------------------------------ data
def text_rows():
    if args.data == "finetome":
        from datasets import load_dataset
        d = load_dataset("mlabonne/FineTome-100k", split=f"train[:{args.rows}]")
        role = {"human": "user", "gpt": "assistant", "system": "system"}
        convs = [[{"role": role.get(t["from"], t["from"]), "content": t["value"]} for t in r["conversations"]] for r in d]
    else:
        import random
        rnd = random.Random(0)
        words = "the quick brown fox jumps over a lazy dog while seven bright stars watch quietly above".split()
        convs = []
        for i in range(args.rows):
            q = " ".join(rnd.choice(words) for _ in range(rnd.randint(8, 30)))
            a = " ".join(rnd.choice(words) for _ in range(rnd.randint(20, 120)))
            convs.append([{"role": "user", "content": f"Repeat after me {i}: {q}"}, {"role": "assistant", "content": a}])
    texts = []
    for c in convs:
        texts.append(inner_tok.apply_chat_template(c, tokenize=False))
    return texts


def vision_rows():
    from PIL import Image
    rows = []
    if args.data == "latex_ocr":
        from datasets import load_dataset
        d = load_dataset("unsloth/LaTeX_OCR", split=f"train[:{args.rows}]")
        for r in d:
            rows.append({"messages": [
                {"role": "user", "content": [{"type": "image", "image": r["image"]},
                                             {"type": "text", "text": "Write the LaTeX representation for this image."}]},
                {"role": "assistant", "content": [{"type": "text", "text": r["text"]}]}]})
    else:
        colors = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0)}
        names = list(colors)
        for i in range(args.rows):
            c = names[i % 4]
            img = Image.new("RGB", (64 + 32 * (i % 3), 64), colors[c])
            rows.append({"messages": [
                {"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": "What color is this image?"}]},
                {"role": "assistant", "content": [{"type": "text", "text": f"The image is {c}."}]}]})
    return rows


# ------------------------------------------------------------------ train
STEP_T = []


def do_train():
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class CB(TrainerCallback):
        def on_step_begin(self, a, s, c, **k):
            torch.cuda.synchronize(); self.t = time.time()

        def on_step_end(self, a, s, c, **k):
            torch.cuda.synchronize(); STEP_T.append(round(time.time() - self.t, 3))
            log(f"step {s.global_step} {STEP_T[-1]}s")

    common = dict(output_dir=os.path.join(args.out, "trainer"), per_device_train_batch_size=args.bs,
                  gradient_accumulation_steps=args.ga, max_steps=args.steps, learning_rate=2e-4, warmup_steps=2,
                  logging_steps=1, optim=args.optim, seed=3407, report_to="none", save_strategy="no",
                  bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported())
    if args.task == "vision":
        from unsloth.trainer import UnslothVisionDataCollator
        FastVisionModel.for_training(model)
        ds = vision_rows()
        cfg = SFTConfig(**common, remove_unused_columns=False, dataset_text_field="",
                        dataset_kwargs={"skip_prepare_dataset": True}, max_length=args.seq)
        trainer = SFTTrainer(model=model, processing_class=tok, data_collator=UnslothVisionDataCollator(model, tok),
                             train_dataset=ds, args=cfg, callbacks=[CB()])
    else:
        from datasets import Dataset
        ds = Dataset.from_dict({"text": text_rows()})
        RES["sample_text"] = ds[0]["text"][:400]
        extra_cfg = {"pad_to_multiple_of": args.pad_to, "padding_free": False} if args.pad_to else {}
        cfg = SFTConfig(**common, dataset_text_field="text", max_length=args.seq, packing=args.packing, **extra_cfg)
        trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg, callbacks=[CB()])
    shapes = RES.setdefault("micro_batches", [])
    collate = trainer.data_collator

    def logged_collate(features):
        batch = collate(features)
        ids = batch.get("input_ids")
        shapes.append(list(ids.shape) if ids is not None else None)
        log(f"micro-batch {len(shapes)} input_ids {shapes[-1]}")
        return batch

    trainer.data_collator = logged_collate
    if getattr(trainer, "train_dataset", None) is not None and hasattr(trainer, "_get_collator_with_removed_columns"):
        pass
    torch.cuda.reset_peak_memory_stats()
    out = trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    gn = [h.get("grad_norm") for h in trainer.state.log_history if "loss" in h]
    st = sorted(STEP_T[1:]) or STEP_T
    RES["train"] = {"losses": losses, "grad_norms": gn, "step_s": STEP_T,
                    "step_median_s": st[len(st) // 2] if st else None, "runtime": out.metrics.get("train_runtime")}
    log("TRAIN", json.dumps(RES["train"])); dump()


phase("train", do_train)
mem("train_peak")


# ------------------------------------------------------------------ generate + reference logits
def prompt_inputs():
    if args.task == "vision":
        from PIL import Image
        img = Image.new("RGB", (64, 64), (0, 0, 255))
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color is this image?"}]}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return tok(images=[img], text=[text], return_tensors="pt").to("cuda")
    msgs = [{"role": "user", "content": "Why is the sky blue? Answer in one sentence."}]
    text = inner_tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return inner_tok([text], return_tensors="pt").to("cuda")


def do_generate():
    API.for_inference(model)
    inp = prompt_inputs()
    with torch.no_grad():
        logits = model(**inp).logits[:, -8:].float().cpu()
        logits2 = model(**inp).logits[:, -8:].float().cpu()
    RES["aa_logit_diff"] = (logits - logits2).abs().max().item()
    torch.save({"inputs": {k: v.cpu() for k, v in inp.items()}, "logits": logits}, os.path.join(args.out, "ref.pt"))
    t = time.time()
    g = model.generate(**inp, max_new_tokens=24, do_sample=False)
    n = g.shape[1] - inp["input_ids"].shape[1]
    txt = inner_tok.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
    RES["generate"] = {"text": txt, "new_tokens": n, "s": round(time.time() - t, 2), "logit_absmax": logits.abs().max().item()}
    log("GENERATE", json.dumps(RES["generate"])); dump()


try:
    phase("generate", do_generate)
except Exception:
    pass
if not args.no_save:
    ad = os.path.join(args.out, "adapter")

    def do_save():
        model.save_pretrained(ad); tok.save_pretrained(ad)
        RES["adapter_files"] = sorted(os.listdir(ad))
        RES["adapter_mb"] = round(sum(os.path.getsize(os.path.join(ad, f)) for f in os.listdir(ad)) / 2**20, 1)
        cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
        RES["adapter_cfg"] = {k: cfg.get(k) for k in ("base_model_name_or_path", "target_modules", "target_parameters", "r")}
        log("SAVED", RES["adapter_files"], RES["adapter_mb"], "MB"); dump()

    phase("save", do_save)
    if args.merge:
        def do_merge():
            md = os.path.join(args.out, "merged")
            model.save_pretrained_merged(md, tok, save_method="merged_16bit")
            RES["merged_files"] = sorted(os.listdir(md))[:30]
            log("MERGED", RES["merged_files"]); dump()
        phase("merge", do_merge)
    if args.gguf:
        def do_gguf():
            gd = os.path.join(args.out, "lora_gguf")
            model.save_pretrained_gguf(gd, tok, save_method="lora")
            RES["gguf_files"] = [(f, os.path.getsize(os.path.join(gd, f))) for f in os.listdir(gd)]
            log("GGUF", RES["gguf_files"]); dump()
        try:
            phase("gguf", do_gguf)
        except Exception:
            pass
RES["status"] = "OK"
dump()
log("DONE")
