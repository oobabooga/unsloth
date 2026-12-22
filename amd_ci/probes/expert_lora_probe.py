#!/usr/bin/env python3
"""Train an expert LoRA with FastLanguageModel, save, load in plain transformers + PEFT and again in Unsloth."""
import argparse, json, os, subprocess, sys, tempfile
from importlib.metadata import version
COMMON = '''
import os, sys, json, torch
work, fam, bits, patt = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
IDS = torch.arange(5, 37)[None].cuda()
base, adapter = work + "/base", work + "/adapter"
def layers(m):  # what the adapter is, layer by layer: no rounding involved
    out = {}
    for n, x in m.named_modules():
        a = getattr(x, "lora_A", None)
        if a is not None and "default" in a:
            k = n.split("model.model.", 1)[-1] + ":" + str(getattr(x, "parameter_name", None) or "").replace("weight", "")  # PEFT reaches a Linear through its .weight
            out[k] = (x.r["default"], float(x.scaling["default"]), a["default"].weight.detach().float().cpu(), x.lora_B["default"].weight.detach().float().cpu())
    return out
def logits(m):
    with torch.no_grad(): return m(input_ids=IDS).logits.float().cpu()
'''
MAKE = COMMON + '''
import transformers
from transformers import AutoTokenizer
torch.manual_seed(0)
k = dict(vocab_size=151936, hidden_size=64, intermediate_size=96, moe_intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
if fam == "glm4_moe": c = transformers.Glm4MoeConfig(**k, head_dim=16, n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1)
elif fam == "qwen2_moe": c = transformers.Qwen2MoeConfig(**k, shared_expert_intermediate_size=80, num_experts=4, num_experts_per_tok=2)
else: c = transformers.Qwen3MoeConfig(**k, head_dim=16, num_experts=4, num_experts_per_tok=2)
transformers.AutoModelForCausalLM.from_config(c).to(torch.bfloat16).save_pretrained(base)
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B").save_pretrained(base)
'''
TRAIN = COMMON + '''
from unsloth import FastLanguageModel
import unsloth, unsloth_zoo
print("ZOO", unsloth_zoo.__file__)
m, t = FastLanguageModel.from_pretrained(base, max_seq_length=128, load_in_4bit=bits=="4", dtype=torch.bfloat16)
kw = dict(rank_pattern={"down_proj": 4}, alpha_pattern={"down_proj": 32}) if patt == "1" else {}
m = FastLanguageModel.get_peft_model(m, r=8, lora_alpha=16, **kw)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-2)
for i in range(3):
    with torch.autocast("cuda", dtype=torch.bfloat16): loss = m(input_ids=IDS, labels=IDS).loss
    loss.backward(); opt.step(); opt.zero_grad(); print("LOSS", loss.item())
m.eval(); want = logits(m)
with m.disable_adapter(): off = logits(m)
m.save_pretrained(adapter)
lay = layers(m)
m.float(); want32 = logits(m)
with m.disable_adapter(): off32 = logits(m)
torch.save((want, off, want32, off32, lay), work + "/want.pt")
print("CFG", {k: v for k, v in json.load(open(adapter + "/adapter_config.json")).items() if "target" in k or "pattern" in k})
'''
CMP = '''
want, off, want32, off32, lay = torch.load(work + "/want.pt")
mine = layers(m)
bad = sorted(set(lay) ^ set(mine)) + [k for k in lay if k in mine and not (lay[k][:2] == mine[k][:2] and torch.equal(lay[k][2], mine[k][2]) and torch.equal(lay[k][3], mine[k][3]))]
m.float(); got32 = logits(m)
print("RESULT " + json.dumps(dict(n_layers=len(lay), bad_layers=bad[:6], rel_err32=((got32-want32).norm()/(off32-want32).norm()).item(), rel_err=((got-want).norm()/(off-want).norm()).item(), lora_effect=(off-want).abs().max().item(), device=str(m.device))))
'''
PLAIN = COMMON + '''
import transformers
from peft import PeftModel
q = dict(quantization_config=transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)) if bits=="4" else {}
m = transformers.AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"":0}, **q)
m = PeftModel.from_pretrained(m, adapter).eval()
got = logits(m)
assert "unsloth" not in sys.modules
WHO = "plain_peft"
''' + CMP
RELOAD = COMMON + '''
from unsloth import FastLanguageModel
m, t = FastLanguageModel.from_pretrained(adapter, max_seq_length=128, load_in_4bit=bits=="4", dtype=torch.bfloat16)
got = logits(m.eval()); WHO = "unsloth_reload"
print("LIVE", m.peft_config["default"].target_modules, m.peft_config["default"].target_parameters)
''' + CMP

CELLS = (("glm4_moe","16","0"),("glm4_moe","16","1"),("qwen2_moe","16","0"),("qwen2_moe","16","1"),("qwen3_moe","16","0"),("glm4_moe","4","0"))

def main():
    ap = argparse.ArgumentParser()
    for a in ("--state","--checkout","--out"): ap.add_argument(a, required=True)
    args = ap.parse_args()
    import torch
    obs = dict(state=args.state, torch=torch.__version__, hip=torch.version.hip, gpu=torch.cuda.is_available(), cells={})
    if obs["gpu"]: obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    for p in ("transformers","peft","unsloth","bitsandbytes"):
        try: obs[p] = version(p)
        except Exception as e: obs[p] = repr(e)
    checkout = os.path.abspath(args.checkout)
    for fam, bits, patt in CELLS:
        if bits == "4" and "Error" in obs["bitsandbytes"]: continue  # cannot be a 4-bit load here
        work = tempfile.mkdtemp(dir=os.environ.get("RUNNER_TEMP")); cell = obs["cells"][f"{fam}-{bits}bit" + ("-patterns" if patt == "1" else "")] = {}
        for step, src in (("make",MAKE),("train",TRAIN),("plain",PLAIN),("reload",RELOAD)):
            env = dict(os.environ, UNSLOTH_COMPILE_LOCATION=work + "/cc")
            if step in ("make","plain"):  # keep only the import audit hook: no Unsloth here
                env["PYTHONPATH"] = os.environ.get("AMD_CI_AUDIT_SITE", "")
            r = subprocess.run([sys.executable,"-c",src,work,fam,bits,patt],capture_output=True,text=True,env=env,cwd=work)
            c = cell[step] = dict(rc=r.returncode)
            for l in r.stdout.splitlines():
                if l.startswith("RESULT "): c.update(json.loads(l[7:]))
                elif l.startswith(("ZOO","LOSS","CFG","LIVE")): c.setdefault("lines",[]).append(l[:900])
            if r.returncode: c["err"] = r.stderr[-1500:]
            print(args.state, fam, bits, patt, step, json.dumps(c)[:1800], flush=True)
            if r.returncode and step in ("make","train"): break
    with open(args.out,"w",encoding="utf-8") as f: json.dump(obs,f,indent=1)
if __name__ == "__main__": main()
