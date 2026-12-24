"""Rounding and time of the Qwen3-VL-2B patch embedding on real pixels, eager and through torch.compile: convolution, plain matmul, the change."""
import json, time, os; os.environ["UNSLOTH_PATCH_EMBED_LINEAR"] = "1"
import unsloth
import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import hf_hub_download, HfApi
from safetensors import safe_open
from transformers import AutoProcessor
from datasets import load_dataset
from unsloth.kernels.rocm_patch_conv import install_patch_conv_matmul
R = "unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit"; W = {}
for f in [x for x in HfApi().list_repo_files(R) if x.endswith(".safetensors")]:
    with safe_open(hf_hub_download(R, f), "pt") as s:
        for k in s.keys():
            if "patch_embed.proj" in k: W[k.split(".")[-1]] = s.get_tensor(k)
class Embed(nn.Module):
    def __init__(self, way):
        super().__init__(); self.way = way; self.proj = nn.Conv3d(3, 1024, (2, 16, 16), (2, 16, 16)); self.proj.load_state_dict(W); self.proj.cuda().bfloat16()
        if way == "change": assert install_patch_conv_matmul(self) == 1
    def forward(self, x):
        x = x.view(-1, 3, 2, 16, 16)
        return (F.linear(x.flatten(1), self.proj.weight.flatten(1), self.proj.bias) if self.way == "plain matmul" else self.proj(x)).view(-1, 1024)
p = AutoProcessor.from_pretrained(R); imgs = [r["image"].convert("RGB") for r in load_dataset("unsloth/LaTeX_OCR", split="train[:3]")]; imgs += [im.resize((s, s * 2 // 3)) for im, s in zip(imgs, (672, 900, 1100))]
for auto in (False, True):
    for comp in (False, True):
        for way in ("conv", "plain matmul", "change"):
            m = Embed(way); f = torch.compile(m, fullgraph=True, dynamic=True) if comp else m
            for i, im in enumerate(imgs):
                x = p.image_processor(images=[im], return_tensors="pt")["pixel_values"].cuda().bfloat16()
                if way == "conv" and x.shape[0] > 1500: continue
                ref = F.linear(x.cpu().double(), W["weight"].flatten(1).double(), W["bias"].double())
                with torch.autocast("cuda", torch.bfloat16, enabled=auto):
                    f(x); y = f(x); torch.cuda.synchronize(); t = time.perf_counter()
                    for _ in range(20): f(x)
                    torch.cuda.synchronize(); ms = (time.perf_counter() - t) * 50
                d = y.detach().cpu().double() - ref; row = d.square().mean(1).sqrt()
                print("ACC", json.dumps(dict(autocast=auto, compiled=comp, way=way, patches=x.shape[0], dtype=str(y.dtype)[6:], ms=round(ms, 3), right=round(float((y.detach().cpu() == ref.bfloat16()).double().mean()), 5), row_median=round(float(row.median()) * 1e3, 4), row_worst=round(float(row.max()) * 1e3, 4))), flush=True)
