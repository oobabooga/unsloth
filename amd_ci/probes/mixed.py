import argparse
import json
from pathlib import Path
import runpy
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--checkout", type=Path)
parser.add_argument("--state")
parser.add_argument("--out", type=Path)
args = parser.parse_args()
source = args.checkout / "studio/backend/core/training/grpo.py"
reward = runpy.run_path(str(source))["build_reward_functions"]([{"type":"numeric_match"}])[0][0]
torch.manual_seed(3407)
policy = torch.nn.Linear(16,2,bias=False,device="cuda")
initial = policy.weight.detach().clone()
x = torch.ones(1,16,device="cuda")
data = {"hip":torch.version.hip, "device":torch.cuda.get_device_name(), "source":str(source.resolve())}
for name, answer in (("mixed","3 1/2"), ("tex",r"3\frac{1}{2}"), ("control","3.5")):
    with torch.no_grad():
        policy.weight.copy_(initial)
    scores = reward(completions=["3.5","0.5"],answer=[answer]*2)
    rewards = torch.tensor(scores,device="cuda")
    advantages = (rewards-rewards.mean())/(rewards.std()+1e-4)
    logp = policy(x).log_softmax(-1).flatten()
    ratio = torch.exp(logp-logp.detach())
    loss = -torch.minimum(ratio*advantages, ratio.clamp(.8,1.2)*advantages).mean()
    optimizer = torch.optim.SGD(policy.parameters(),lr=.01)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    data[name] = {"scores":scores, "delta":(policy.weight-initial)[:,0].detach().cpu().tolist()}
args.out.write_text(json.dumps(data),encoding="utf-8")
