import argparse
import ast
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

parser = argparse.ArgumentParser()
parser.add_argument("--state", required=True)
parser.add_argument("--checkout", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
import unsloth
import torch

path = args.checkout / "unsloth/models/rl_replacements.py"
nodes = [f for f in ast.parse(path.read_text(encoding="utf-8")).body
         if getattr(f,"name",None) in ("_unsloth_grpo_sample_weight_mode", "_unsloth_grpo_sample_weight",
            "_unsloth_trl_masks_unscorable", "_unsloth_grpo_zero_constant_objectives")]
ns = {"torch":torch}
exec(compile(ast.Module(nodes,[]),str(path),"exec"),ns)
data = dict(hip=torch.version.hip, device=torch.cuda.get_device_name(), tests=[])
os.environ["UNSLOTH_GRPO_ZERO_VARIANCE_EXCLUDE"]="1"
for n in (6,7,8,11,13,17,31,33,65):
    flat = torch.tensor([0.3,0.9,0.1,1.7,3.3,-0.3,5.7], device="cuda")
    r = flat[:,None].expand(-1,n).clone()
    r = torch.cat([r,r.clone()])
    r[len(flat):,::2] += 0.00001
    mask = torch.ones(r.numel(),3,device="cuda",dtype=torch.long)
    for mode in ("","prompt"):
        os.environ["UNSLOTH_GRPO_LOSS_AGGREGATION"]=mode
        trainer = NS(num_generations=n,args=NS(loss_type="dapo"),multi_objective_aggregation="sum_then_normalize",
                     reward_weights=torch.ones(1,device="cuda"),accelerator=NS(gather=lambda x:x),
                     _metrics={"train":defaultdict(list)})
        w = ns["_unsloth_grpo_sample_weight"](trainer,"train",r.reshape(-1,1),mask,None,slice(None))
        x = torch.zeros_like(mask,dtype=torch.float64,requires_grad=True)
        grad, = torch.autograd.grad((x.exp()*w[:,None]).sum(),x)
        excluded,kept = grad.chunk(2)
        data["tests"].append(dict(n=n,mode=mode,gpu=grad.is_cuda,wrong_flat=int(excluded.count_nonzero()),
                                  kept_err=float((kept*kept.numel()-1).abs().max()),
                                  excluded=trainer._metrics["train"]["frac_reward_zero_std_excluded"][0]))
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(data),encoding="utf-8")
