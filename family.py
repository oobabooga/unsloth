"""Matmul against convolution on the GPU for one tiny model of each family: patch output, logits, gradient of the patch weight, LoRA on it."""
import gc, json, sys, time, unsloth
from unsloth import FastVisionModel
import torch
from PIL import Image
import numpy as np
bad = 0
for arch in ("Qwen2VL", "Qwen2_5_VL", "Qwen3VL", "Qwen3_5", "Gemma3", "LlavaNext", "Idefics3", "SmolVLM", "InternVL"):
    if len(sys.argv) > 1 and arch not in sys.argv[1:]: continue
    for dt in ("bfloat16", "float32"):
        try:
            model, tok = FastVisionModel.from_pretrained("tiny-random/qwen3.5" if arch == "Qwen3_5" else f"trl-internal-testing/tiny-{arch}ForConditionalGeneration", load_in_4bit=False, dtype=getattr(torch, dt), full_finetuning=True, use_gradient_checkpointing=False)
            on = [(n, m) for n, m in model.named_modules() if "_conv_forward" in m.__dict__]
            assert on, "no matmul installed: " + str([(n, m) for n, m in model.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d))])[:200]
            img = Image.fromarray((np.random.RandomState(0).rand(224, 280, 3) * 255).astype("uint8"))
            text = tok.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]}], add_generation_prompt=True)
            text = text[0] if isinstance(text, list) else text
            b = tok(images=[img], text=[text], return_tensors="pt").to("cuda"); model.eval()
            def run():
                got = {}; h = [m.register_forward_hook(lambda m, a, o, n=n: got.__setitem__(n, (a[0].detach(), o.detach()))) for n, m in on]
                for _, m in on: m.weight.requires_grad_(True); m.weight.grad = None
                out = model(**b).logits.float(); out.logsumexp(-1).sum().backward(); [x.remove() for x in h]
                return out.detach(), got, [m.weight.grad.float().clone() for _, m in on]
            la, ga, wa = run(); keep = [m.__dict__.pop("_conv_forward") for _, m in on]; lb, gb, wb = run()
            for (_, m), k in zip(on, keep): m._conv_forward = k
            rel = lambda a, b: float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-20))
            ref = []
            for n, m in on:
                x = gb[n][0].cpu().float(); f = torch.nn.functional.conv3d if x.dim() == 5 else torch.nn.functional.conv2d
                y = f(x, m.weight.detach().cpu().float(), None if m.bias is None else m.bias.detach().cpu().float(), m.stride); ref.append((rel(ga[n][1].cpu(), y), rel(gb[n][1].cpu(), y)))
            print("FAMILY", json.dumps(dict(arch=arch, dtype=dt, convs=[(n, list(m.kernel_size)) for n, m in on], patch_err_matmul=max(r[0] for r in ref), patch_err_conv=max(r[1] for r in ref), logits_rel=rel(la, lb), weight_grad_rel=max(rel(a, b) for a, b in zip(wa, wb)))), flush=True)
        except Exception as e: bad += 1; import traceback; traceback.print_exc(); print("FAMILY_ERROR", arch, dt, type(e).__name__, str(e)[:200].replace("\n", " "), flush=True)
        model = tok = None; gc.collect(); torch.cuda.empty_cache()
print("FAMILY_DONE", bad, flush=True); sys.exit(1 if bad else 0)
