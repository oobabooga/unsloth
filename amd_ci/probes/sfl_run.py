"""One worker of the SFL study: claims jobs from plan.jsonl, trains one LoRA run per job, appends a JSON line."""
import argparse, fcntl, gc, json, lzma, os, random, sys, time, traceback
p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--model", required=True); p.add_argument("--data", required=True)
p.add_argument("--load4", type=int, required=True); p.add_argument("--worker", type=int, default=0)
p.add_argument("--deadline", type=float, default=1e18)
a = p.parse_args()
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
import torch
from transformers import DataCollatorForSeq2Seq, TrainerCallback, set_seed
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
GPU = torch.cuda.is_available()
BF16 = GPU and torch.cuda.is_bf16_supported(including_emulation=False)
D = json.load(lzma.open(a.data, "rt"))
MAXLEN, BS, R = 512, 8, 16
if os.environ.get("SFL_DRY"): D["tune"] = D["tune"][:16]; D["report"] = D["report"][:16]; MAXLEN = 128
NGEN = 2 if os.environ.get("SFL_DRY") else 64
TM = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TOK = {}

def sync():
    if GPU: torch.cuda.synchronize()

def load():
    m, t = FastLanguageModel.from_pretrained(a.model, max_seq_length=MAXLEN, load_in_4bit=bool(a.load4), dtype=None)
    return m, getattr(t, "tokenizer", t)

def encode(tok, rows):
    end = {"<|im_end|>": "<|im_end|>\n", "<|eot_id|>": "<|eot_id|>", "<end_of_turn>": "<end_of_turn>\n"}
    tpl = tok.chat_template or ""
    end = next((v for k, v in end.items() if k in tpl), tok.eos_token)
    out = []
    for q, r in rows:
        pre = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
        x = tok(pre, add_special_tokens=False)["input_ids"]; y = tok(r + end, add_special_tokens=False)["input_ids"]
        ids = (x + y)[:MAXLEN]; lab = ([-100] * len(x) + y)[:MAXLEN]
        if len(ids) - len(x) < 8: continue
        out.append(dict(input_ids=ids, attention_mask=[1] * len(ids), labels=lab))
    return out

def data(tok):
    if not TOK:
        TOK["train"] = [encode(tok, D["train"][s * 640:(s + 1) * 640]) for s in range(3)]
        for k in ("tune", "report"): TOK[k] = sorted(encode(tok, D[k]), key=lambda r: len(r["input_ids"]))
        g = tok(D["general"], add_special_tokens=False)["input_ids"]
        TOK["gen"] = [dict(input_ids=g[i * MAXLEN:(i + 1) * MAXLEN], attention_mask=[1] * MAXLEN,
                           labels=g[i * MAXLEN:(i + 1) * MAXLEN]) for i in range(NGEN)]
        TOK["coll"] = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)
        print("DATA", len(TOK["tune"]), len(TOK["report"]), [len(x) for x in TOK["train"]], repr(tok.decode(TOK["tune"][3]["input_ids"]))[-400:], flush=True)
    return TOK

def batches(rows, coll, bs):
    for i in range(0, len(rows), bs):
        yield {k: v.to("cuda" if GPU else "cpu") for k, v in coll(rows[i:i + bs]).items()}

def nll(model, rows, coll):
    was = model.training; model.eval(); tot = n = 0; per = []
    with torch.no_grad(), torch.autocast("cuda" if GPU else "cpu", dtype=torch.bfloat16 if BF16 or not GPU else torch.float16):
        for b in batches(rows, coll, BS):
            c = int((b["labels"][:, 1:] != -100).sum()); l = float(model(**b).loss)
            tot += l * c; n += c; per.append(round(l, 5))
    model.train(was)
    return tot / n, per

def peft_kw(arm):
    kw = dict(r=R, target_modules=TM, lora_alpha=16, lora_dropout=0.0, bias="none", init_lora_weights=True)
    if arm == "rslora": kw["use_rslora"] = True
    elif arm == "alpha32": kw["lora_alpha"] = 32
    elif arm == "dora": kw["use_dora"] = True
    elif arm == "pissa": kw["init_lora_weights"] = "pissa_niter_16"
    elif arm in ("gaussian", "olora", "orthogonal", "mica", "eva", "corda", "lora_ga"): kw["init_lora_weights"] = arm
    if arm == "eva":
        from peft import EvaConfig; kw["eva_config"] = EvaConfig(rho=1.0)
    if arm == "corda":
        from peft.tuners.lora.config import CordaConfig; kw["corda_config"] = CordaConfig(corda_method="ipm")
    if arm == "lora_ga":
        from peft import LoraGAConfig; kw["lora_ga_config"] = LoraGAConfig()
    return kw

def build(job, model, tok, T):
    arm = job["arm"]; kw = peft_kw(arm)
    calib = [T["train"][job["seed"] % 3][i:i + BS] for i in range(0, 32, BS)]
    def run(backward):
        # CorDA's covariance hook takes one sequence at a time.
        for rows in calib if backward else [[r] for c in calib for r in c]:
            b = next(batches(rows, T["coll"], BS)); out = model(**b).loss
            if backward: out.backward()
    if arm in ("corda", "lora_ga"):
        from peft import LoraConfig
        cfg = LoraConfig(task_type="CAUSAL_LM", **kw)
        if arm == "corda":
            from peft.tuners.lora.corda import preprocess_corda
            with torch.no_grad(): preprocess_corda(model, cfg, run_model=lambda: run(False))
        else:
            from peft import preprocess_loraga
            model.train(); preprocess_loraga(model, cfg, lambda: run(True)); model.zero_grad(set_to_none=True)
    model = FastLanguageModel.get_peft_model(model, use_gradient_checkpointing="unsloth" if job.get("gc") else False,
                                             random_state=3407 + job["seed"], **kw)
    if arm == "eva":
        from peft import initialize_lora_eva_weights
        initialize_lora_eva_weights(model, [next(batches(r, T["coll"], BS)) for r in calib], show_progress_bar=False)
    return model

def run(job):
    t0 = time.time(); set_seed(3407 + job["seed"])
    if GPU: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model, tok = load(); T = data(tok); sync(); t1 = time.time()
    model = build(job, model, tok, T); sync(); init_s = time.time() - t1
    init_peak = torch.cuda.max_memory_allocated() / 2**30 if GPU else 0
    arm, H = job["arm"], job["h"]
    kw = dict(warmup_steps=5, lr_scheduler_type="linear", weight_decay=0.001, optim="adamw_8bit" if GPU else "adamw_torch")
    if arm == "wd0": kw["weight_decay"] = 0.0
    if arm == "wd0.1": kw["weight_decay"] = 0.1
    if arm == "warm0": kw["warmup_steps"] = 0
    if arm == "warm10pct": kw["warmup_steps"] = max(1, H // 10)
    if arm == "cosine": kw["lr_scheduler_type"] = "cosine"
    if arm == "constant": kw["lr_scheduler_type"] = "constant_with_warmup"
    if arm.startswith("lp"): kw["loraplus_lr_ratio"] = float(arm[2:])
    if arm == "muon": kw["optim"] = "muon"
    rec = dict(job, arm=arm, init_s=round(init_s, 3), init_peak=round(init_peak, 3), evals={}, model=a.model, load4=a.load4,
               trainable=sum(x.numel() for x in model.parameters() if x.requires_grad))
    timing = job.get("timing")
    def ev(step):
        e = rec["evals"][str(step)] = {}
        for k in ("tune", "report") if step else ("report",): e[k], e[k + "_b"] = nll(model, T[k], T["coll"])
        if step in (0, H): e["gen"], e["gen_b"] = nll(model, T["gen"], T["coll"])
    # Step 0 only where the init may move the model: the default, and inits that rewrite the bf16 base weight.
    if job.get("step0"): ev(0)
    marks = [] if timing else sorted({min(30, H), H})
    stamps, losses = [], []
    class CB(TrainerCallback):
        def on_step_begin(self, args, state, control, **k):
            sync(); self.t = time.time()
        def on_step_end(self, args, state, control, **k):
            sync(); stamps.append(time.time() - self.t)
            if state.global_step in marks: ev(state.global_step)
        def on_log(self, args, state, control, logs=None, **k):
            if logs and "loss" in logs: losses.append(round(float(logs["loss"]), 4))
    args = SFTConfig(output_dir=f"{a.dir}/out_{a.worker}", per_device_train_batch_size=BS, gradient_accumulation_steps=1,
                     max_steps=H, learning_rate=job["lr"], logging_steps=1, save_strategy="no", report_to="none",
                     seed=3407 + job["seed"], data_seed=3407 + job["seed"], bf16=BF16, fp16=GPU and not BF16, use_cpu=not GPU,
                     max_length=MAXLEN, remove_unused_columns=False, dataset_kwargs={"skip_prepare_dataset": True},
                     dataloader_num_workers=0, disable_tqdm=True, **kw)
    tr = SFTTrainer(model=model, processing_class=tok, args=args, train_dataset=Dataset.from_list(T["train"][job["seed"] % 3]),
                    data_collator=T["coll"], callbacks=[CB()])
    if GPU and timing: sync(); torch.cuda.reset_peak_memory_stats()
    tr.train()
    if GPU: rec.update(peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3), peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 3),
                       gpu=torch.cuda.get_device_name(0), card_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
    s = sorted(stamps[10:]) or stamps
    opt = tr.optimizer
    while hasattr(opt, "optimizer"): opt = opt.optimizer
    rec.update(step_ms=round(1000 * s[len(s) // 2], 2), losses=losses, wall_s=round(time.time() - t0, 1), opt=type(opt).__name__, lora_dtype=str(next(x.dtype for x in model.parameters() if x.requires_grad)),
               opt_mod=type(opt).__module__, groups=[(round(g.get("initial_lr", g["lr"]), 8), g["weight_decay"], len(g["params"])) for g in opt.param_groups],
               versions=[torch.__version__, unsloth.__file__, __import__("peft").__version__, __import__("transformers").__version__], scale=next((float(m.scaling["default"]) for m in model.modules() if isinstance(getattr(m, "scaling", None), dict) and "default" in m.scaling), None))
    return rec

def claim():
    with open(f"{a.dir}/lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        taken = set(open(f"{a.dir}/taken").read().split()) if os.path.exists(f"{a.dir}/taken") else set()
        for l in open(f"{a.dir}/plan.jsonl"):
            j = json.loads(l)
            if j["id"] not in taken:
                open(f"{a.dir}/taken", "a").write(j["id"] + "\n"); return j
    return None

while time.time() < a.deadline:
    job = claim()
    if job is None: break
    try:
        r = run(job)
    except Exception as e:
        traceback.print_exc(); r = dict(job, error=repr(e)[:600], evals={}, model=a.model, load4=a.load4)
    with open(f"{a.dir}/results.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    e = r["evals"]; print("DONE", r["id"], r.get("wall_s"), r.get("step_ms"), r.get("error"), {k: (round(v["report"], 4), round(v.get("gen", 0), 4)) for k, v in e.items()}, flush=True)
    gc.collect(); gc.collect()
    if GPU:
        torch.cuda.empty_cache()
        if torch.cuda.memory_allocated() > 1.5 * 2**30: print("LEAK", torch.cuda.memory_allocated() / 2**30, flush=True); os.execv(sys.executable, [sys.executable] + sys.argv)
print("WORKER END", a.worker, flush=True)
