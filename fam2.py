"""python fam2.py run ARCH DTYPE OUT.pt | cmp A B NAME      one tiny model per process, the environment decides what runs"""
import json, sys, torch
if sys.argv[1] == "cmp":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3]); rel = lambda x, y: None if x is None or y is None else float((x - y).abs().max() / x.abs().max().clamp_min(1e-20))
    print("FAMILY", json.dumps(dict(pair=sys.argv[4], logits=rel(a["l"], b["l"]), patch_out=rel(a["o"], b["o"]), weight_grad=rel(a["g"], b["g"]), grad_missing=[a["g"] is None, b["g"] is None])), flush=True); sys.exit()
import unsloth; from unsloth import FastVisionModel
from PIL import Image; import numpy as np
arch, dt = sys.argv[2], getattr(torch, sys.argv[3])
model, tok = FastVisionModel.from_pretrained({"Qwen3_5": "tiny-random/qwen3.5"}.get(arch, f"trl-internal-testing/tiny-{arch}ForConditionalGeneration"), load_in_4bit=False, dtype=dt, full_finetuning=True, use_gradient_checkpointing=False)
img = Image.fromarray((np.random.RandomState(0).rand(224, 280, 3) * 255).astype("uint8"))
try: text = tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}], add_generation_prompt=True, tokenize=False)
except Exception: text = None
if isinstance(text, list): text = text[0]
if not isinstance(text, str) or "image" not in text: text = "<image>hi"
b = tok(images=[img], text=[text], return_tensors="pt").to("cuda"); model.eval()
m = [x for x in model.modules() if isinstance(x, (torch.nn.Conv2d, torch.nn.Conv3d)) and tuple(x.kernel_size) == tuple(x.stride)][0]; m.weight.requires_grad_(True); got = []
m.register_forward_hook(lambda m, a, o: got.append(o.detach().float().cpu()))
l = model(**b).logits.float(); l.logsumexp(-1).sum().backward(); g = m.weight.grad
print("FAMILY", json.dumps(dict(arch=arch, dtype=sys.argv[3], matmul="_conv_forward" in m.__dict__, kernel=list(m.kernel_size), requires_grad=l.requires_grad, grad=None if g is None else float(g.float().norm()))), flush=True)
torch.save(dict(l=l.detach().cpu(), o=got[0], g=None if g is None else g.float().cpu()), sys.argv[4])
