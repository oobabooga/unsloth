"""LoRA gradients on the real model: which of the convolution and the matmul in bf16 is nearer to fp32, and how far apart are two runs that differ only by rounding.
python grads2.py run WAY B_STD OUT.pt | cmp REF.pt A.pt NAME | lorab"""
import json, os, sys, time
import torch
if sys.argv[1] == "cmp":
    r, a = torch.load(sys.argv[2]), torch.load(sys.argv[3]); o = {}
    for n in r["g"]:
        x, y = r["g"][n].double().flatten(), a["g"][n].double().flatten()
        if x.norm() == 0: continue
        k = "patch_embed" if "patch_embed" in n else "vision" if "visual" in n else "language"; o.setdefault(k, []).append((float((x - y).norm() / x.norm()), float(torch.dot(x, y) / (x.norm() * y.norm()).clamp_min(1e-300))))
    med = lambda v: sorted(v)[len(v) // 2]
    print("G2", json.dumps(dict(pair=sys.argv[4], loss_ref=r["loss"], loss=a["loss"], patch_out_rel=float((r["o"].double() - a["o"].double()).norm() / r["o"].double().norm()), **{k: dict(n=len(v), rel_median=round(med([d for d, _ in v]), 5), rel_worst=round(max(d for d, _ in v), 5), cos_median=round(med([c for _, c in v]), 5), cos_worst=round(min(c for _, c in v), 5)) for k, v in o.items()})), flush=True); sys.exit()
if sys.argv[1] == "lorab":
    for n in (256, 1100, 2300):
        c = torch.nn.Conv3d(16, 1024, 1, 1, bias=False).cuda().bfloat16(); x = torch.randn(n, 16, 1, 1, 1, device="cuda").bfloat16(); T = []
        for _ in range(2):
            torch.cuda.synchronize(); t = time.perf_counter(); c(x).float().sum().backward(); torch.cuda.synchronize(); T.append(round(time.perf_counter() - t, 3))
        print("G2", json.dumps(dict(lora_B_conv_1x1x1=n, seconds=T)), flush=True)
    sys.exit()
way, std, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]; ref = way == "fp32"; dt = torch.float32 if ref else torch.bfloat16
os.environ["UNSLOTH_PATCH_EMBED_LINEAR"] = "1" if way == "matmul" else "0"
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from datasets import load_dataset
if way == "conv_imm": torch.backends.miopen.immediate = True
model, tok = FastVisionModel.from_pretrained("unsloth/Qwen3-VL-2B-Instruct", load_in_4bit=False, dtype=dt, max_seq_length=2048, use_gradient_checkpointing=False)
model = FastVisionModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=0, target_modules=["q_proj", "v_proj", "qkv", "linear_fc1", "linear_fc2", "proj"], use_gradient_checkpointing=False)
torch.manual_seed(1)
with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n and std: p.normal_(0, std)
FastVisionModel.for_training(model)
r = load_dataset("unsloth/LaTeX_OCR", split="train[:1]")[0]
b = UnslothVisionDataCollator(model, tok)([{"messages": [{"role": "user", "content": [{"type": "text", "text": "Write the LaTeX representation for this image."}, {"type": "image", "image": r["image"].convert("RGB")}]}, {"role": "assistant", "content": [{"type": "text", "text": r["text"]}]}]}])
b = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in b.items()}
got = []; proj = [m for n, m in model.named_modules() if n.endswith("patch_embed.proj")][0]; proj.register_forward_hook(lambda m, a, o: got.append(o.detach().float().cpu()))
if way == "conv_noise":  # the convolution with its output moved by one rounding step at random places
    def shake(m, a, o): g = torch.Generator(device="cuda").manual_seed(0); return o * (1 + (torch.rand(o.shape, device="cuda", generator=g) < 0.5).to(o.dtype) * 2.0 ** -8 * (torch.randint(0, 2, o.shape, device="cuda", generator=g) * 2 - 1).to(o.dtype))
    proj.base_layer.register_forward_hook(shake)
with torch.autocast("cuda", dt, enabled=not ref): loss = model(**b).loss
loss.backward()
print("G2", json.dumps(dict(way=way, b_std=std, loss=loss.item(), matmul={n[-30:]: "_conv_forward" in m.__dict__ for n, m in model.named_modules() if isinstance(m, torch.nn.Conv3d)})), flush=True)
torch.save(dict(loss=loss.item(), o=got[0], g={n: p.grad.float().cpu() for n, p in model.named_parameters() if p.grad is not None}), out)
