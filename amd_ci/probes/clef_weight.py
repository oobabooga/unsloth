# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import contextlib
import json
import sys
import types
from pathlib import Path

parser = argparse.ArgumentParser()
for k in ("state", "checkout", "out"):
    parser.add_argument("--" + k, required=True)
args = parser.parse_args()
sys.path.insert(0, args.checkout)
from unsloth import DecisionTrainer
from transformers import TrainingArguments
import torch


class Network(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3, 3, bias=False)
        self.encoder.config = types.SimpleNamespace(_attn_implementation="eager")
        self.encoder.disable_adapter = contextlib.nullcontext
        self.head = torch.nn.Linear(3, 3, bias=False)

    def forward(self, input_ids, marker_mask, head=None):
        x = torch.nn.functional.one_hot(input_ids, 3).float()
        return (head or self.head)(self.encoder(x)), None


class Sequential(DecisionTrainer):
    def _get_train_sampler(self, train_dataset=None):
        return torch.utils.data.SequentialSampler(self.train_dataset)


def run(size, records):
    torch.manual_seed(17)
    net = Network().to("cuda")
    def weights():
        return torch.cat([p.detach().flatten() for p in net.parameters()])
    w = weights()
    dataset = []
    for record in records:
        q = torch.tensor(record)
        dataset.append(dict(input_ids=q%3, marker_mask=torch.ones(len(q),3,dtype=torch.bool),
                            target=torch.nn.functional.one_hot(q//2,3).float(), ordinal=q<2))
    cfg = TrainingArguments(output_dir=str(Path(args.out).parent/"train"),
        per_device_train_batch_size=size, gradient_accumulation_steps=4//size, max_steps=1,
        max_grad_norm=0., report_to="none", save_strategy="no", learning_rate=1e-3)
    tr = Sequential(model=net, args=cfg, train_dataset=dataset, label_smoothing=.1,
        brier_weight=.5, ordinal_weight=1., optimizers=(torch.optim.SGD(net.parameters(),lr=.1),None),
        data_collator=lambda rows:{k:torch.cat([r[k] for r in rows]) for k in rows[0]})
    tr._reference_head = torch.nn.Linear(3, 3, bias=False).to("cuda")
    tr.kl_weight = 1.
    loss = tr.train().training_loss
    return loss, weights()-w


out = dict(hip=torch.version.hip,device=torch.cuda.get_device_name())
for name, records in (("mixed",[[0],[2],[1,4,5],[3,4,5]]),("equal",[[0],[1],[2],[3]])):
    loss, delta = run(4,records)
    rows = []
    for size in [2,1]:
        other, step = run(size,records)
        rows.append(dict(size=size, loss=other, error=abs(other-loss), weight_error=(step-delta).abs().max().item(),
                         update=step.norm().item(),gpu=step.is_cuda))
    out[name] = dict(full=loss, rows=rows)
Path(args.out).write_text(json.dumps(out),encoding="utf-8")
