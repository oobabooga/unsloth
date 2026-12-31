import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
for arg in ("state", "checkout", "out"):
    p.add_argument("--" + arg, required=True)
a = p.parse_args()
sys.path.insert(0, a.checkout)
import unsloth
from unsloth.utils import token_budget
import torch
import accelerate
from accelerate.data_loader import prepare_data_loader, skip_first_batches

assert Path(token_budget.__file__).resolve().is_relative_to(Path(a.checkout).resolve())
torch.manual_seed(321)
model = torch.nn.Embedding(32, 8).to("cuda")
opt = torch.optim.SGD(model.parameters(), lr=0.01)
obs = dict(hip=torch.version.hip, accelerate=accelerate.__version__, steps=0, rows=[], skip=[], grads=[])

class Batch(torch.utils.data.BatchSampler):
    epoch = 0
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __iter__(self):
        order = torch.randperm(32, generator=torch.Generator().manual_seed(321+self.epoch))
        return iter(order.view(-1,2).tolist())

def prepare():
    loader = torch.utils.data.DataLoader(range(32), batch_sampler=Batch(range(32),2,False))
    return prepare_data_loader(loader, num_processes=2, process_index=rank,
                               device=torch.device("cuda"), put_on_device=True)

for rank in range(2):
    loader = prepare()
    for e in range(3):
        ref = Batch(range(32),2,False)
        ref.set_epoch(e)
        want = list(ref)[rank::2]
        loader.set_epoch(e)
        got = []
        for ids in loader:
            got.append(ids.tolist())
            opt.zero_grad()
            z = model(ids)
            loss = (z[0]-z[1]).square().mean()
            loss.backward()
            obs["grads"].append(model.weight.grad.norm().item())
            opt.step()
            obs["steps"] += int(ids.is_cuda and z.is_cuda and torch.isfinite(loss))
        obs["rows"].append(got == want)
        rest = skip_first_batches(prepare(),3)
        rest.set_epoch(e)
        obs["skip"].append([b.tolist() for b in rest] == want[3:])
Path(a.out).write_text(json.dumps(obs), encoding="utf-8")
