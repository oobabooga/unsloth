import argparse
import hashlib
import json
import runpy
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
args = p.parse_args()
source = args.checkout / "studio/backend/core/training/grpo.py"
factory = runpy.run_path(str(source))["build_reward_functions"]
rows = []
for mode in ["auto", "last_number"]:
    reward = factory([dict(type="numeric_match", extract=mode)])[0][0]
    for amount in ["-$1,000/2", "−€1000 / 2", r"-$\frac{1,000}{2}", "$1,000/2", "-500"]:
        scores = reward(completions=["-500", "500"], answer=[amount, amount])
        rewards = torch.tensor(scores, device="cuda")
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
        logits = torch.zeros(2, device="cuda", requires_grad=True)
        logp = logits.log_softmax(0)
        ratio = (logp - logp.detach()).exp()
        loss = -torch.min(ratio * advantages, ratio.clamp(.8, 1.2) * advantages).mean()
        loss.backward()
        with torch.no_grad():
            logits.add_(logits.grad, alpha=-.1)
        rows.append([scores, logits.tolist()])
args.out.write_text(json.dumps(dict(rows=rows, hip=torch.version.hip,
    gpu=torch.cuda.get_device_name(), source=hashlib.sha256(source.read_bytes()).hexdigest())),
    encoding="utf-8")
