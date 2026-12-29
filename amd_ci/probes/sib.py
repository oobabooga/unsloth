"""Every trainer that scores generated or long rows: gradient at max_seq_length 80 against 512, same rows.
usage: sib.py TREE KIND OUT.json [k=v ...]"""
import sys, os, json, traceback, inspect, dataclasses, time
tree, kind, out = sys.argv[1:4]
kw = dict(a.split("=", 1) for a in sys.argv[4:])
sys.path.insert(0, os.path.abspath(tree))
import unsloth
assert unsloth.__file__.startswith(os.path.abspath(tree)), unsloth.__file__
from unsloth import FastLanguageModel
import torch, trl, transformers
from datasets import Dataset
from transformers import set_seed, TrainerCallback
NAME = kw.get("model", "trl-internal-testing/tiny-LlamaForCausalLM-3.2")
CHAT = kind in ("gkd", "gold", "sdft", "sdpo")
P, C = int(kw.get("prompt", 16 if CHAT else 60)), int(kw.get("comp", 40))
SMALL = int(kw.get("small", 80))
CPU = not torch.cuda.is_available()
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
def mk(n, s):
    r = torch.Generator().manual_seed(s); return " ".join(words[i] for i in torch.randint(0, 10, (n,), generator=r))
def find(name):
    import importlib
    base = kind if kind != "distillation" else "distillation"
    for modname in ("trl", f"trl.experimental.{base}", f"trl.experimental.{base}.{base}_trainer", f"trl.trainer.{base}_trainer",
                    f"trl.trainer.{base}_config", f"trl.experimental.{base}.{base}_config", "trl.experimental.nash_md","trl.experimental.async_grpo"):
        try: m = importlib.import_module(modname)
        except Exception: continue
        if getattr(m, name, None) is not None and inspect.isclass(getattr(m, name)): return getattr(m, name)
    raise ImportError(name)
NAMES = dict(grpo="GRPO", rloo="RLOO", online_dpo="OnlineDPO", xpo="XPO", nash_md="NashMD", gkd="GKD", gold="GOLD", distillation="Distillation",
  sdft="SDFT", sdpo="SDPO", ppo="PPO", dpo="DPO", kto="KTO", orpo="ORPO", cpo="CPO", bco="BCO", reward="Reward", sft="SFT", prm="PRM", gmpo="GMPO")
def fresh(msl, seed=3407, lora=True, **k):
    set_seed(seed)
    m, tok = FastLanguageModel.from_pretrained(NAME, max_seq_length=msl, load_in_4bit=False, dtype=torch.float32, **k)
    if lora:
        m = FastLanguageModel.get_peft_model(m, r=8, target_modules=["q_proj", "v_proj", "o_proj", "up_proj"], lora_alpha=16, lora_dropout=0,
            bias="none", use_gradient_checkpointing="unsloth" if kw.get("gc", "unsloth") == "unsloth" else kw["gc"] == "True", random_state=seed)
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n: p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(p))
    return m, tok
def reward(completions=None, **k):
    return [float(sum(map(ord, c if isinstance(c, str) else c[0]["content"])) % 17) for c in completions]
def rows(tok):
    trim = lambda s, n: tok.decode(tok(s, add_special_tokens=False)["input_ids"][:n])
    ps = [trim(mk(400, i), P if i % 2 == 0 else P // 2) for i in range(8)]
    a, b = [trim(mk(400, 50 + i), C) for i in range(8)], [trim(mk(400, 90 + i), C - 3) for i in range(8)]
    if kind in ("grpo", "rloo", "online_dpo", "xpo", "nash_md", "gmpo"): return dict(prompt=ps)
    if kind == "distillation": return dict(prompt=ps)
    if kind == "sdft": return dict(prompt=[[dict(role="user", content=p)] for p in ps], privileged_context=[trim(mk(400, 7 + i), 10) for i in range(8)])
    if kind == "sdpo": return dict(prompt=[[dict(role="user", content=p)] for p in ps], privileged_context=[trim(mk(400, 7 + i), 10) for i in range(8)])
    if kind in ("gkd", "gold"): return dict(messages=[[dict(role="user", content=p), dict(role="assistant", content=x)] for p, x in zip(ps, a)])
    if kind in ("dpo", "orpo", "cpo"): return dict(prompt=ps, chosen=a, rejected=b)
    if kind in ("kto", "bco"): return dict(prompt=ps, completion=a, label=[i % 2 == 0 for i in range(8)])
    if kind == "reward": return dict(chosen=[p + x for p, x in zip(ps, a)], rejected=[p + x for p, x in zip(ps, b)])
    if kind == "sft": return dict(text=[p + x for p, x in zip(ps, a)])
    if kind == "ppo": return dict(input_ids=[tok(p, add_special_tokens=False)["input_ids"][:P] for p in ps])
def judge_kw(sig):
    if "judge" not in sig: return dict(reward_funcs=[reward])
    from trl import BasePairwiseJudge
    class J(BasePairwiseJudge):
        def judge(self, prompts, completions, shuffle_order=True, return_scores=False):
            r = lambda c: sum(map(ord, c if isinstance(c, str) else c[0]["content"])) % 17
            if return_scores: return [0.9 if r(a) >= r(b) else 0.2 for a, b in completions]
            return [0 if r(a) >= r(b) else 1 for a, b in completions]
    return dict(judge=J())
def run(msl):
    if not CPU: torch.cuda.reset_peak_memory_stats()
    m, tok = fresh(msl) if kind != "reward" else fresh(msl, num_labels=1)
    if kw.get("sftafter"): pass
    Tt, Cc = find(NAMES[kind] + "Trainer"), find(NAMES[kind] + "Config")
    cfg = dict(output_dir="/tmp/ov_" + kind + str(os.getpid()), learning_rate=0.0, max_steps=1, per_device_train_batch_size=4, num_generations=2, logging_steps=1,
        report_to="none", save_strategy="no", seed=3407, optim="sgd", max_grad_norm=1e9, bf16=False, fp16=False, max_completion_length=C, max_new_tokens=C,
        response_length=C, lmbda=1.0, shuffle_dataset=False, temperature=0.9, max_length=512, max_prompt_length=256, use_cpu=CPU, remove_unused_columns=False,
        num_ppo_epochs=1, num_mini_batches=1, total_episodes=4, missing_eos_penalty=None, dataset_num_proc=1, beta=0.04 if kind in ("grpo", "rloo") else None)
    if kind == "ppo": cfg.pop("max_steps"); cfg["local_rollout_forward_batch_size"] = 4
    if kind in ("dpo", "kto", "orpo", "cpo", "bco", "reward", "sft", "online_dpo", "xpo", "nash_md"): cfg.pop("remove_unused_columns")
    for k, v in kw.items():
        if k.startswith("cfg."): cfg[k[4:]] = eval(v)
    params = set(inspect.signature(Cc.__init__).parameters) | {f.name for f in dataclasses.fields(Cc)}
    cfg = {k: v for k, v in cfg.items() if k in params and v is not None}
    sig = inspect.signature(Tt.__init__).parameters
    par = next((b for b in Tt.__mro__ if "args" in inspect.signature(b.__init__).parameters and "kwargs" not in inspect.signature(b.__init__).parameters), Tt)
    sig = set(inspect.signature(Tt.__init__).parameters) | set(inspect.signature(par.__init__).parameters)
    for b in Tt.__mro__: 
        try: sig |= set(inspect.signature(b.__init__).parameters)
        except Exception: pass
    cap = {}
    class CB(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **k): grab(model)
    def grab(model):
        cap.setdefault("g", {n: p.grad.detach().double().cpu() for n, p in model.named_parameters() if p.grad is not None})
    args = Cc(**cfg)
    data = rows(tok)
    ds = Dataset.from_dict(data)
    extra = dict(processing_class=tok, train_dataset=ds)
    if "callbacks" in sig: extra["callbacks"] = [CB()]
    if kind in ("grpo", "rloo", "sdpo", "gmpo"): extra["reward_funcs"] = [reward]
    if kind in ("online_dpo", "xpo", "nash_md"): extra.update(judge_kw(sig))
    if kind in ("xpo", "nash_md"): extra["ref_model"] = fresh(msl, lora=False)[0]
    if kind in ("gkd", "gold", "distillation"): extra["teacher_model"] = fresh(msl, seed=11)[0]
    if kind == "ppo":
        from transformers import AutoModelForSequenceClassification
        rm = lambda: AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=1, torch_dtype=torch.float32)
        set_seed(1); extra.update(reward_model=rm(), value_model=rm(), ref_model=fresh(msl, lora=False)[0], eval_dataset=ds)
    # Longest row any fast backbone sees while it trains, before a cut.
    set_seed(3407)
    tr = Tt(model=m, args=args, **extra)
    if kind == "ppo":
        opt = tr.optimizer; step0 = opt.step
        def step(*a, **k): grab(tr.model); return step0(*a, **k)
        opt.step = step
    from unsloth.models import llama as L
    tr.train()
    flags = [n for n, mm in m.named_modules() if getattr(mm, "_unsloth_allow_packed_overlength", False)]
    if not cap.get("g"): raise RuntimeError("no gradient captured")
    # SFT on the same model afterwards still cuts.
    after = None
    if not CPU and kind != "reward":  # its head would index past the cut row
        bb = next(x for x in m.modules() if hasattr(x, "embed_tokens") and hasattr(x, "layers"))
        seen = []
        h = bb.layers[0].register_forward_pre_hook(lambda mod, a, k: seen.append((a[0] if a else k["hidden_states"]).shape[1]), with_kwargs=True)
        m.train(); m(input_ids=torch.ones(1, msl + 7, dtype=torch.long, device="cuda")); h.remove(); after = [msl + 7, seen[-1]]
    return cap["g"], [h.get("loss") for h in tr.state.log_history if "loss" in h][:1], flags[:2], after
res = dict(tree=os.path.basename(os.path.abspath(tree)), kind=kind, model=NAME, trl=trl.__version__, tf=transformers.__version__, torch=torch.__version__)
grads = {}
for i, msl in enumerate([512, 512, SMALL] + ([512] if kw.get("aa") else [])):
    t = time.time()
    try:
        g, loss, flags, after = run(msl)
        if i == 0: continue  # warm-up: the first run draws extra random numbers
        n = float(sum((v ** 2).sum() for v in g.values()) ** 0.5)
        import hashlib
        h = hashlib.sha1(b"".join(g[k].numpy().tobytes() for k in sorted(g))).hexdigest()[:10]
        r = dict(peak_mb=None if CPU else round(torch.cuda.max_memory_allocated() / 2**20, 1), sha=h, grad_norm=n, loss=loss, flags=flags, after=after)
        if "ref" in grads:
            ref = grads["ref"]
            r["rel"] = float(sum(((g[k] - ref[k]) ** 2).sum() for k in ref) ** 0.5 / max(sum((v ** 2).sum() for v in ref.values()) ** 0.5, 1e-30))
        else: grads["ref"] = g
    except BaseException as e:
        r = dict(error=f"{type(e).__name__}: {str(e)[:260]}", where=[f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)][-16:])
        if kw.get("v"): traceback.print_exc()
    res[f"{msl}" if f"{msl}" not in res else f"{msl}b"] = r
    print("CASE", kind, msl, json.dumps(r), f"{time.time()-t:.0f}s", flush=True)
    if "error" in r and ("CUDA" in r["error"] or "Accelerator" in r["error"]): break
json.dump(res, open(out, "w"))
