# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from datasets import Dataset

parser = argparse.ArgumentParser()
parser.add_argument("--state")
parser.add_argument("--checkout", type=Path)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
backend = args.checkout.resolve() / "studio/backend"
sys.path.insert(0, str(backend))
from core.training import grpo

assert Path(grpo.__file__).resolve() == backend / "core/training/grpo.py"
specs = [{"type": "exact_match"}, {"type": "numeric_match"}]
with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "qa.parquet")
    Dataset.from_dict({"question": ["2+2", "3+3"], "answer": [{"value":"4"}, {"text":"6"}]}).to_parquet(path)
    rows = Dataset.from_parquet(path, cache_dir=tmp)
    data, prompt, answer = grpo.build_prompt_dataset(rows, rewards=specs)
    refs = list(data["answer"])
    obs = dict(state=args.state, refs=refs, gpu=torch.cuda.get_device_name(), hip=torch.version.hip,
               warning=grpo.check_answers(rows, data, prompt, answer, specs))
    for fn in grpo.build_reward_functions(specs)[0]:
        scores = fn(completions=["4","5","6","7"], answer=[a for a in refs for _ in range(2)])
        rewards = torch.tensor(scores, device="cuda").reshape(2,2)
        advantage = (rewards-rewards.mean(1,keepdim=True))/(rewards.std(1,keepdim=True)+1e-4)
        torch.manual_seed(3407)
        policy = torch.nn.Linear(2,2,bias=False,device="cuda")
        opt = torch.optim.SGD(policy.parameters(),lr=0.1)
        inputs = torch.eye(2,device="cuda")
        initial = policy(inputs).detach().clone()
        logp = policy(inputs).log_softmax(-1)
        ratio = (logp-logp.detach()).exp()
        loss = -torch.min(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        loss.backward()
        opt.step()
        obs[fn.__name__] = dict(scores=scores, delta=(policy(inputs)-initial).detach().tolist())
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(obs), encoding="utf-8")
