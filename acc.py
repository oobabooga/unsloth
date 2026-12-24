"""Rounding of the Qwen3-VL-2B patch embedding in bf16 on real pixels: convolution and matmul against float64."""
import json, torch, torch.nn.functional as F
from huggingface_hub import hf_hub_download, HfApi
from safetensors import safe_open
from transformers import AutoProcessor
from datasets import load_dataset
R = "unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit"; W = {}
for f in [x for x in HfApi().list_repo_files(R) if x.endswith(".safetensors")]:
    with safe_open(hf_hub_download(R, f), "pt") as s:
        for k in s.keys():
            if "patch_embed.proj" in k: W[k.split(".")[-1]] = s.get_tensor(k)
w, b = W["weight"].cuda().bfloat16(), W["bias"].cuda().bfloat16(); p = AutoProcessor.from_pretrained(R)
imgs = [r["image"].convert("RGB") for r in load_dataset("unsloth/LaTeX_OCR", split="train[:6]")]
def ulp(y): return torch.ldexp(torch.ones_like(y), (torch.frexp(y.abs().clamp_min(1e-30))[1] - 8).int())
for i, im in enumerate(imgs[:4]):
    x = p.image_processor(images=[im], return_tensors="pt")["pixel_values"].cuda().bfloat16(); n = x.shape[0]; x3 = x.view(n, 3, 2, 16, 16); wl = w.flatten(1); out = {}
    ref = F.linear(x.cpu().double(), wl.cpu().double(), b.cpu().double()); best = ref.bfloat16()
    torch.backends.miopen.immediate = False; out["conv"] = F.conv3d(x3, w, b, (2, 16, 16)).view(n, -1)
    torch.backends.miopen.immediate = True; out["conv, immediate mode"] = F.conv3d(x3, w, b, (2, 16, 16)).view(n, -1); torch.backends.miopen.immediate = False
    out["matmul"] = F.linear(x, wl, b); out["matmul, bias added after"] = F.linear(x, wl) + b; out["matmul in fp32, rounded once"] = F.linear(x.float(), wl.float(), b.float()).bfloat16()
    for k, y in out.items():
        e = (y.cpu().double() - ref).abs() / ulp(ref)
        print("ACC", json.dumps(dict(image=i, patches=n, way=k, correctly_rounded=round(float((y.cpu() == best).double().mean()), 5), mean_err_ulp=round(float(e.mean()), 5), max_err_ulp=round(float(e.max()), 2), rms=float((y.cpu().double() - ref).square().mean().sqrt()), same_bits_as_conv=round(float((y == out["conv"]).double().mean()), 5))), flush=True)
