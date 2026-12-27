# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
for opt in ("state", "checkout", "out"):
    p.add_argument("--" + opt, required=True)
a = p.parse_args()
sys.path.insert(0, a.checkout)
import unsloth
import torch
import unsloth_zoo.rl_replacements as rr

result = dict(hip=torch.version.hip, src=rr.__file__, own_tree=Path(rr.__file__).resolve().is_relative_to(Path(a.checkout).resolve()), device=torch.cuda.get_device_name())
update = rr.grpo_adaptive_entropy_update
for dtype in (torch.float32, torch.float16, torch.bfloat16):
    t = SimpleNamespace(args=SimpleNamespace(entropy_target=1., entropy_coef_delta=.005, entropy_coef_min=0., entropy_coef_max=.02),
        entropy_coef=.01, accelerator=SimpleNamespace(reduce=lambda x, reduction:x))
    mask = torch.tensor([[1,1],[1,1],[1,0]], device="cuda")
    ent = torch.tensor([[3.,3.],[.5,.5],[2.,4.]], device="cuda", dtype=dtype, requires_grad=True)
    for step in (0, 1):
        t.accelerator.sync_gradients = bool(step)
        w = torch.tensor([0.,.25,.5], device="cuda") * step
        update(t, ent, mask, **({"sample_weight": w} if "sample_weight" in inspect.signature(update).parameters else {}))
    coef = rr.grpo_adaptive_entropy_coef(t)
    weights = rr.grpo_entropy_bonus_weights(mask, None, coef, {"sample_weight":w}, trl_version="1.20.0")
    grad = torch.autograd.grad(rr.UnslothGRPOEntropyBonus.apply(ent, weights, 1., None), ent)[0]
    result[str(dtype)] = [t._last_world_entropy, coef, grad.is_cuda, grad.float().tolist(), t._entropy_window_stats is None]
Path(a.out).write_text(json.dumps(result), encoding="utf-8")
