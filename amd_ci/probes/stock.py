"""Stock TRL + PEFT gradient on the rows step.py saved. stock.py stock IN.pt [IN2.pt ...]"""
import sys, torch, json, dataclasses, inspect
import trl, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer, RLOOConfig, RLOOTrainer
assert "unsloth" not in sys.modules
import os
dev = "cuda" if torch.cuda.is_available() and not os.environ.get("OV_CPU") else "cpu"
attn = os.environ.get("OV_ATTN", "sdpa")
def cmpg(u, g):
    """relative error overall, by LoRA matrix kind, by first / last layer, plus cosine and best scale"""
    r = lambda ks: float(sum(((u[n].double()-g[n])**2).sum() for n in ks)**0.5) / max(float(sum((g[n]**2).sum() for n in ks))**0.5, 1e-30)
    ks = [n for n in g if n in u]; o = dict(all=round(r(ks), 6))
    for t in ("q_proj", "v_proj", "o_proj", "up_proj", "lora_A", "lora_B", ".layers.0.", ".layers.15.", ".layers.29."):
        z = [n for n in ks if t in n]
        if z: o[t] = round(r(z), 5)
    d = float(sum((u[n].double()*g[n]).sum() for n in ks)); uu = float(sum((u[n].double()**2).sum() for n in ks)); gg = float(sum((g[n]**2).sum() for n in ks))
    o["cos"] = round(d / (uu*gg)**0.5, 6); o["scale"] = round(d / gg, 5); return o
for path in sys.argv[2:]:
    try: d = torch.load(path, weights_only=False)
    except FileNotFoundError: print("RESULT", json.dumps(dict(path=path, missing=True))); continue
    r = d["res"]; inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d["cap"]["inputs"].items()}
    set_seed(3407)
    tok = AutoTokenizer.from_pretrained(d["name"])
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(d["name"], torch_dtype=torch.float32, attn_implementation=attn)
    m = get_peft_model(m, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","v_proj","o_proj","up_proj"], bias="none"))
    miss = [n for n, p in m.named_parameters() if "lora_" in n and n not in d["lora"]]; assert not miss, miss[:3]
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n in d["lora"]: p.copy_(d["lora"][n])
    Cc, Tt = (GRPOConfig, GRPOTrainer) if r["kind"] == "grpo" else (RLOOConfig, RLOOTrainer)
    a = Cc(output_dir="/tmp/st", per_device_train_batch_size=4, num_generations=2, max_completion_length=inp["completion_ids"].shape[1], report_to="none", beta=r["beta"], bf16=False, fp16=False, use_cpu=dev=="cpu")
    t = Tt(model=m, processing_class=tok, reward_funcs=[lambda completions, **k: [0.0]*len(completions)], args=a, train_dataset=Dataset.from_dict({"prompt": ["a"]*8}))
    model = t.model.train().to(dev)
    ids = torch.cat([inp["prompt_ids"], inp["completion_ids"]], 1); mask = torch.cat([inp["prompt_mask"], inp["completion_mask"]], 1); keep = inp["completion_ids"].shape[1]
    score = lambda: t._get_per_token_logps_and_entropies(model, ids, mask, keep)[0]
    micro = d["cap"].get("micro") or [d["cap"]["inputs"]]
    t.args.gradient_accumulation_steps = t.current_gradient_accumulation_steps = len(micro); t._prepare_inputs = lambda x: x
    if not hasattr(t, "_step"): t._step = 0
    first = (ids, mask, inp)
    for one in micro:
        inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in one.items()}
        ids = torch.cat([inp["prompt_ids"], inp["completion_ids"]], 1); mask = torch.cat([inp["prompt_mask"], inp["completion_mask"]], 1); keep = inp["completion_ids"].shape[1]
        for k in ("ref_per_token_logps", "old_per_token_logps", "sampling_per_token_logps", "max_left_pad"): inp.pop(k, None)
        with torch.no_grad():
            if r["kind"] == "rloo": inp["old_logps"] = (score() * inp["completion_mask"]).sum(1)
            if r["beta"] and r["kind"] == "grpo":
                with model.disable_adapter(): inp["ref_per_token_logps"] = score()
        if r["kind"] == "grpo": inp.setdefault("num_items_in_batch", sum(x["completion_mask"].sum() for x in micro).to(dev))
        t.training_step(model, inp, None)
    ids, mask, inp = first; keep = inp["completion_ids"].shape[1]
    g = {n: p.grad.double().cpu() for n, p in model.named_parameters() if p.grad is not None}
    u = {n: v.double() for n, v in d["cap"]["grads"].items()}
    rn = float(sum((v**2).sum() for v in g.values())**0.5)
    rel = float(sum(((u[n]-g[n])**2).sum() for n in g)**0.5) / rn
    print("RESULT", json.dumps(dict(path=path.split("/")[-1], micro=len(micro), items=[float(x["num_items_in_batch"]) for x in micro if "num_items_in_batch" in x], dev=dev, attn=attn, stock_norm=rn, unsloth_norm=r["grad_norm"], rel=rel, keys=len(set(u)&set(g)), trl=trl.__version__, parts=cmpg(u, g))), flush=True)
    if d.get("hand"):
        model.zero_grad(set_to_none=True); lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        lp = lg[:, -keep-1:-1].float().log_softmax(-1).gather(-1, inp["completion_ids"][..., None])[..., 0]; cm = inp["completion_mask"]
        (-(lp*cm).sum(1)/cm.sum(1)*inp["advantages"].flatten()).mean().backward()
        gh = {n: p.grad.double().cpu() for n, p in model.named_parameters() if p.grad is not None}
        for k, h in d["hand"].items(): print("RESULT", json.dumps(dict(path=path.split("/")[-1], hand=k, lp_max=float((h["lp"]-lp.detach().cpu()).abs().max()), rel=cmpg(h["g"], gh)["all"], parts=cmpg(h["g"], gh))), flush=True)
        print("RESULT", json.dumps(dict(path=path.split("/")[-1], hand="stock trainer vs stock by hand", parts=cmpg(g, gh))), flush=True)
