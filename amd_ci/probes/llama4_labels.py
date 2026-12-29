import argparse
import json
from pathlib import Path
import torch
from unsloth_zoo import vision_utils

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--state", required=True)
a = p.parse_args()
assert Path(vision_utils.__file__).resolve().is_relative_to(a.checkout.resolve())

class Scout:
    pad_token_id = 200018
    tokens = {"<|image_start|>":200080,"<|image_end|>":200081,"<|tile_x_separator|>":200084,
              "<|tile_y_separator|>":200085,"<|image|>":200090,"<|patch|>":200092}
    def convert_tokens_to_ids(self,tokens):
        return [self.tokens.get(t) for t in tokens]

mask_ids = vision_utils.get_padding_tokens_ids(Scout()).to("cuda")
ids = torch.tensor([200000,200080,200092,200084,200092,200085,200090,200092,200081,45,10338,26,200008],device="cuda")
labels = ids.masked_fill(torch.isin(ids,mask_ids),-100)
torch.manual_seed(17)
x=torch.randn(len(ids)-1,202048,device="cuda",requires_grad=True)
loss=torch.nn.functional.cross_entropy(x,labels[1:])
loss.backward()
ref=torch.nn.functional.cross_entropy(x[-4:].double(),ids[-4:])
active=x.grad.abs().sum(1).ne(0)
a.out.write_text(json.dumps(dict(gpu=x.is_cuda,device=torch.cuda.get_device_name(),
    markers=int(active[:-4].sum()),text=int(active[-4:].sum()),loss=loss.item(),expected=ref.item(),
    mask=sorted(mask_ids.tolist()))), encoding="utf-8")
