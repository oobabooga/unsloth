import argparse
import json
import sys
import tempfile
import weakref
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout")
p.add_argument("--out", type=Path)
args = p.parse_args()
sys.path.insert(0, args.checkout)
from unsloth.kernels import utils as U
from unsloth.models.llama import FastLlamaModel
from unsloth.models.vision import FastBaseModel
import torch
import peft
from peft.utils.hotswap import hotswap_adapter

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(64, 128, bias=False)

rows = []
for loader in (FastLlamaModel, FastBaseModel):
    for dtype in (torch.bfloat16, torch.float16):
        torch.manual_seed(3407)
        model = peft.get_peft_model(Block(), peft.LoraConfig(r=8, target_modules=["q_proj"])).to("cuda")
        proj = model.base_model.model.q_proj
        A, B = proj.lora_A.default.weight, proj.lora_B.default.weight
        with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
            B.normal_()
            saved = A.clone(), B.clone()
            model.save_pretrained(folder)
            A.normal_()
            B.normal_()
            loader.for_inference(model)
            old = U._fast_lora_weights(A, B, dtype)
            x = torch.randn(1, 64, device="cuda", dtype=dtype)
            def decode(pair):
                return (x @ pair[0].T) @ pair[1].T
            before = decode(old)
            refs = weakref.ref(A), weakref.ref(B)
            addresses = A.data_ptr(), B.data_ptr()
            hotswap_adapter(model, folder, adapter_name="default")
            assert addresses == (A.data_ptr(), B.data_ptr())
            loader.for_inference(model)
            live = U._fast_lora_weights(A, B, dtype)
            ref = decode(tuple(t.to(dtype) for t in saved))
            result = decode(live)
            rows.append(dict(loader=loader.__name__, dtype=str(dtype), device=str(result.device),
                loaded=torch.equal(A,saved[0]) and torch.equal(B,saved[1]),
                changed=not torch.equal(before,ref), finite=bool(torch.isfinite(result).all()),
                stable=all(a.data_ptr()==b.data_ptr() for a,b in zip(old,live)),
                matches=torch.equal(result,ref), stale=torch.equal(result,before)))
args.out.write_text(json.dumps(dict(hip=torch.version.hip, peft=peft.__version__, rows=rows)),encoding="utf-8")
