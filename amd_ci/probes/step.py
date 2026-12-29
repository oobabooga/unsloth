"""One lr=0 GRPO/RLOO step, notebook-like. usage: step.py TREE TRAINER MSL BETA OUT [k=v ...]"""
import sys, os, json, re, warnings
tree, kind, msl, beta, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
kw = dict(a.split("=",1) for a in sys.argv[6:])
if kw.get("noamp"): os.environ["UNSLOTH_MIXED_PRECISION"] = "bfloat16"  # both amp flags off: pure float32
if tree != "stock":
    sys.path.insert(0, tree)
    import unsloth
    assert unsloth.__file__.startswith(os.path.abspath(tree)), unsloth.__file__
    from unsloth import FastLanguageModel
import torch, trl, transformers
from datasets import Dataset
name = kw.get("model","trl-internal-testing/tiny-LlamaForCausalLM-3.2")
P, C = int(kw.get("prompt",100)), int(kw.get("comp",32))
from transformers import set_seed
set_seed(3407)
model, tok = FastLanguageModel.from_pretrained(name, max_seq_length=msl, load_in_4bit=False, dtype=torch.float32)
model = FastLanguageModel.get_peft_model(model, r=8, target_modules=["q_proj","v_proj","o_proj","up_proj"], lora_alpha=16,
    lora_dropout=0, bias="none", use_gradient_checkpointing=kw.get("gc","unsloth") if kw.get("gc")!="False" else False, random_state=3407)
g = torch.Generator().manual_seed(0)
with torch.no_grad():
    for n,p in model.named_parameters():
        if "lora_B" in n: p.copy_((torch.randn(p.shape,generator=g)*0.02).to(p))
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()
def mk(n, s): 
    r = torch.Generator().manual_seed(s); return " ".join(words[i] for i in torch.randint(0,10,(n,),generator=r))
lens = [P, P//2] if kw.get("unequal") else [P,P]
def trim(s,n):
    return tok.decode(tok(s,add_special_tokens=False)["input_ids"][:n])
ds = Dataset.from_dict({"prompt":[trim(mk(400,i), lens[i%2]) for i in range(8)]})
def rew(completions, **k): return [float(sum(map(ord, c if isinstance(c,str) else c[0]["content"]))%17) for c in completions]
cfg = dict(output_dir="/tmp/ov_out", learning_rate=0.0, max_steps=int(kw.get("steps",1)), per_device_train_batch_size=4, num_generations=2,
    max_completion_length=C, logging_steps=1, report_to="none", save_strategy="no", seed=3407, beta=beta, optim="sgd", max_grad_norm=1e9,
    shuffle_dataset=False, bf16=False, fp16=False)
if kw.get("cpu"): cfg["use_cpu"]=True
for k,v in kw.items():
    if k.startswith("cfg."): cfg[k[4:]] = eval(v)
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer
Cc, Tt = (GRPOConfig,GRPOTrainer) if kind=="grpo" else (RLOOConfig,RLOOTrainer)
import dataclasses
f = {x.name for x in dataclasses.fields(Cc)} if dataclasses.is_dataclass(Cc) else cfg
cfg = {k:v for k,v in cfg.items() if k in f}
cap = {}
class T(Tt):
    def compute_loss(self, model, inputs, *a, **k):
        if kw.get("cutrows"):  # rows that stop early: EOS, then padding
            for i, n in enumerate(eval(kw["cutrows"])):
                inputs["completion_mask"][i, n:] = 0; inputs["completion_ids"][i, n:] = tok.pad_token_id
                if n < inputs["completion_ids"].shape[1]: inputs["completion_ids"][i, n - 1] = tok.eos_token_id
        got = {kk:(v.detach().cpu().clone() if torch.is_tensor(v) else v) for kk,v in inputs.items()}
        cap.setdefault("inputs", got); cap.setdefault("micro", []).append(got)
        return super().compute_loss(model, inputs, *a, **k)
from transformers import TrainerCallback
class CB(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model=None, **k):
        full = lambda x: x.full_tensor() if hasattr(x, "full_tensor") else x
        cap["grads"] = {n:full(p.grad.detach()).float().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}
tr = T(model=model, processing_class=tok, reward_funcs=[rew], args=Cc(**cfg), train_dataset=ds, callbacks=[CB()])
if kw.get("noamp"): tr._autocast_dtype, tr._autocast_enabled = None, False
tr.train()
gn = float(sum((v.double()**2).sum() for v in cap["grads"].values())**0.5)
res = dict(micro=len(cap["micro"]), ga=tr.args.gradient_accumulation_steps, tree=tree, kind=kind, msl=msl, beta=beta, shape=[tuple(cap["inputs"]["prompt_ids"].shape), tuple(cap["inputs"]["completion_ids"].shape)], grad_norm=gn,
  loss=[h.get("loss") for h in tr.state.log_history if "loss" in h], flag=[n for n,m in model.named_modules() if getattr(m,"_unsloth_allow_packed_overlength",False)][:2],
  mask=cap["inputs"]["completion_mask"].sum(1).tolist(), pmask=cap["inputs"]["prompt_mask"].sum(1).tolist(), adv=cap["inputs"]["advantages"].flatten().tolist(), pad=tok.pad_token_id, eos=tok.eos_token_id, amp=[str(getattr(tr, "_autocast_dtype", None)), getattr(tr, "_autocast_enabled", None), os.environ.get("ACCELERATE_MIXED_PRECISION")], dtypes=sorted({str(p.dtype) for p in model.parameters()}), trl=trl.__version__, tf=transformers.__version__)
rank = int(os.environ.get("RANK", 0)); res.update(rank=rank, world=int(os.environ.get("WORLD_SIZE", 1)), wrapped=type(tr.model_wrapped).__name__, layer=type(next(x for x in model.modules() if hasattr(x,"embed_tokens") and hasattr(x,"layers")).layers[0]).__name__)
if rank: out += f".{rank}"
torch.save(dict(res=res, cap=cap, lora={n:(p.full_tensor() if hasattr(p,'full_tensor') else p).detach().cpu() for n,p in model.named_parameters() if "lora_" in n}, name=name), out)
if kw.get("hand"):  # the same policy-gradient sum without the trainer's loss: adv * mean logp over the completion
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"; import contextlib
    i = {k: v.cuda() for k, v in cap["inputs"].items() if torch.is_tensor(v)}; m = model; m.train()
    ids = torch.cat([i["prompt_ids"], i["completion_ids"]], 1); n = i["completion_ids"].shape[1]; hand = {}
    for name_, ctx in (("fp32", contextlib.nullcontext()), ("bf16", torch.autocast("cuda", torch.bfloat16))):
        m.zero_grad(set_to_none=True)
        with ctx: lg = m(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        lp = lg[:, -n - 1:-1].float().log_softmax(-1).gather(-1, i["completion_ids"][..., None])[..., 0]
        (-(lp * i["completion_mask"]).sum(1) / i["completion_mask"].sum(1) * i["advantages"].flatten()).mean().backward()
        hand[name_] = dict(lp=lp.detach().cpu(), g={k: p.grad.float().cpu().clone() for k, p in m.named_parameters() if p.grad is not None})
    d = torch.load(out, weights_only=False); d["hand"] = hand; torch.save(d, out)
print("RESULT", json.dumps(res))  # hand=
