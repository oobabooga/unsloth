import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import unsloth
from unsloth import context_parallel as cp
from unsloth.utils.packing import install_packed_neftune_alpha
import torch
try:
    from transformers.integrations import neftune_post_forward_hook
except ImportError:
    from transformers.trainer_utils import neftune_post_forward_hook


class Row(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(128, 256)
        self.embed.neftune_noise_alpha = 5.0
        self.embed.register_forward_hook(neftune_post_forward_hook)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids):
        return self.embed(input_ids)


parser = argparse.ArgumentParser()
parser.add_argument("--state")
parser.add_argument("--checkout")
parser.add_argument("--out", type=Path)
args = parser.parse_args()
torch.manual_seed(3407)
model = Row().cuda()
install_packed_neftune_alpha(model)
install_packed_neftune_alpha(model)
result = dict(hip=torch.version.hip, gpu=torch.cuda.get_device_name(), source=unsloth.__file__, rows={})
for width in (64, 61):
    for size in (1, 2, 4):
        for media in (False, True):
            manager = object.__new__(cp.ContextParallelManager)
            manager.backend, manager.size, manager._media_ready = "ulysses", size, True
            manager.mesh = SimpleNamespace(get_local_rank=lambda: 0)
            batch = dict(input_ids=torch.arange(width, device="cuda")[None])
            if media:
                batch["pixel_values"] = torch.ones(1, 3, 4, 4, device="cuda")
            model.zero_grad(set_to_none=True)
            with manager.apply(batch):
                ids = batch["input_ids"]
                out = model(input_ids=ids)
                delta = (out.detach() - model.embed.weight.detach()[ids]).abs().max().item()
                out.square().mean().backward()
                key = f"{width}/{size}/{'media' if media else 'text'}"
                result["rows"][key] = dict(
                    peak=delta, ratio=delta * math.sqrt(width * 256) / 5,
                    grad=model.embed.weight.grad.norm().item(),
                    restored=model.embed.neftune_noise_alpha, cuda=out.is_cuda,
                    local=ids.size(1),
                )
args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
