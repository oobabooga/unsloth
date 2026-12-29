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
    for k in ("ref_per_token_logps", "old_per_token_logps", "sampling_per_token_logps", "max_left_pad"): inp.pop(k, None)
    with torch.no_grad():
        if r["kind"] == "rloo": inp["old_logps"] = (score() * inp["completion_mask"]).sum(1)
        if r["beta"] and r["kind"] == "grpo":
            with model.disable_adapter(): inp["ref_per_token_logps"] = score()
    if r["kind"] == "grpo" and hasattr(t, "_compute_loss"):
        inp.setdefault("num_items_in_batch", inp["completion_mask"].sum())
    loss = t.compute_loss(model, inp); loss.backward()
    g = {n: p.grad.double().cpu() for n, p in model.named_parameters() if p.grad is not None}
    u = {n: v.double() for n, v in d["cap"]["grads"].items()}
    rn = float(sum((v**2).sum() for v in g.values())**0.5)
    rel = float(sum(((u[n]-g[n])**2).sum() for n in g)**0.5) / rn
    print("RESULT", json.dumps(dict(path=path.split("/")[-1], dev=dev, attn=attn, stock_norm=rn, unsloth_norm=r["grad_norm"], rel=rel, keys=len(set(u)&set(g)), trl=trl.__version__)), flush=True)
