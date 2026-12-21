import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state", required=True)
p.add_argument("--checkout", required=True)
p.add_argument("--out", required=True, type=Path)
a = p.parse_args()
root = Path(a.checkout).resolve()
sys.path.insert(0, str(root))
from unsloth.models import _layer_major_ga as ga, portable_resume
import torch
import transformers

class Trainer(transformers.Trainer):
    def __init__(self):
        self.model = torch.nn.Linear(2, 2, device="cuda")
        self.optimizer = self.lr_scheduler = None

t = Trainer()
obs = dict(before=ga._instance_overrides(t), installed=portable_resume.install_portable_resume(t),
           after=ga._instance_overrides(t), blocker=ga._window_blocker(t, t.model),
           device=str(t.model.weight.device), hip=torch.version.hip,
           local=all(Path(m.__file__).resolve().is_relative_to(root) for m in (ga, portable_resume)),
           hooks=all(callable(vars(t).get("_"+k+"_optimizer_and_scheduler")) for k in ("load", "save")))
t._prepare_inputs = lambda x: x
obs["other"] = ga._instance_overrides(t)
a.out.write_text(json.dumps(obs), encoding="utf-8")
