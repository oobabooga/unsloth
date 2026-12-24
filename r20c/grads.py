"""python grads.py run lora|full OUT.pt      one batch: loss and gradients of the tree / UNSLOTH_PATCH_EMBED_LINEAR in use
python grads.py cmp A.pt B.pt NAME        relative gradient difference
python grads.py save DIR                  tiny model: train a step with LoRA on vision and language layers, save, reload, merge, reload"""
import hashlib, json, os, sys
import unsloth
import torch
cmd = sys.argv[1]
if cmd == "cmp":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3]); r = {}
    for n in a["g"]:
        x, y = a["g"][n].float(), b["g"][n].float(); k = "patch_embed" if "patch_embed" in n else "vision" if "visual" in n else "language"
        d = float((x - y).norm() / x.norm().clamp_min(1e-30)) if x.norm() > 0 else float((y.norm() > 0)); r.setdefault(k, []).append((d, n))
    print("GRADCMP", json.dumps(dict(pair=sys.argv[4], loss_a=a["loss"], loss_b=b["loss"], tensors={k: len(v) for k, v in r.items()}, worst={k: [round(max(v)[0], 7), max(v)[1][-60:]] for k, v in r.items()}, median={k: sorted(v)[len(v) // 2][0] for k, v in r.items()})), flush=True); sys.exit()
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from PIL import Image; import numpy as np
CONV = (torch.nn.Conv2d, torch.nn.Conv3d)
def info(m): c = [(n, x) for n, x in m.named_modules() if isinstance(x, CONV)]; return {n[-50:]: "_conv_forward" in x.__dict__ for n, x in c}
def batch(model, tok, w=448, h=320):
    im = Image.fromarray((np.random.RandomState(0).rand(h // 8, w // 8, 3) * 255).astype("uint8")).resize((w, h))
    return UnslothVisionDataCollator(model, tok)([{"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe."}, {"type": "image", "image": im}]}, {"role": "assistant", "content": [{"type": "text", "text": "A field of random coloured squares."}]}]}])
def loss_of(model, b): return model(**{k: v.to("cuda") if hasattr(v, "to") else v for k, v in b.items()}).loss
def conv_ops(f):  # which aten ops really ran
    from torch.profiler import profile, ProfilerActivity as P
    with profile(activities=[P.CPU]) as p: r = f()
    return r, {e.key: e.count for e in p.key_averages() if "conv" in e.key and e.key.startswith("aten::")}
TARGETS = ["q_proj", "v_proj", "qkv", "linear_fc1", "linear_fc2", "proj"]
if cmd == "run":
    full = sys.argv[2] == "full"; f32 = full or sys.argv[2].startswith("lora32"); dt = torch.float32 if f32 else torch.bfloat16
    model, tok = FastVisionModel.from_pretrained("unsloth/Qwen3-VL-2B-Instruct", load_in_4bit=sys.argv[2] in ("lora", "lora32"), full_finetuning=full, dtype=dt, max_seq_length=2048, use_gradient_checkpointing="unsloth")
    if not full:
        model = FastVisionModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=0, target_modules=TARGETS, use_gradient_checkpointing="unsloth")
        torch.manual_seed(1)
        with torch.no_grad(): [p.normal_(0, 0.01) for n, p in model.named_parameters() if "lora_B" in n]  # else lora_A has no gradient
    FastVisionModel.for_training(model); b = batch(model, tok)
    def step():
        with torch.autocast("cuda", dt, enabled=not f32): l = loss_of(model, b)
        l.backward(); return l.item()
    loss, ops = conv_ops(step)
    seen = {}; hooks = [m.register_forward_hook(lambda m, a, o, n=n: seen.__setitem__(n[-45:], [str(a[0].dtype)[6:], str(m.weight.dtype)[6:], None if m.bias is None else str(m.bias.dtype)[6:], str(o.dtype)[6:]])) for n, m in model.named_modules() if isinstance(m, CONV)]
    proj = [m for n, m in model.named_modules() if n.endswith("patch_embed.proj")][0]  # called on its own, outside torch.compile, as the model does: pixels in the weight's dtype
    with torch.no_grad(), torch.autocast("cuda", dt, enabled=not f32): o = proj(torch.randn(560, 3, 2, 16, 16, device="cuda", dtype=proj.weight.dtype))
    [h.remove() for h in hooks]; print("DTYPES input, weight, bias, output", json.dumps(seen), "layer output", str(o.dtype)[6:], flush=True)
    g = {n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None and ("visual" in n or "layers.0." in n or "layers.27." in n)}
    print("GRADRUN", json.dumps(dict(kind=sys.argv[2], matmul=info(model), conv_ops=ops, loss=loss, grads=len(g), patch_grads=[n[-60:] for n in g if "patch_embed" in n], card=torch.cuda.get_device_name(0), torch=torch.__version__)), flush=True)
    torch.save(dict(loss=loss, g=g), sys.argv[3]); sys.exit()
D = sys.argv[2]; from safetensors import safe_open; import glob
def keys(d): 
    r = {}
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with safe_open(f, "pt") as s: r.update({k: s.get_slice(k).get_shape() for k in s.keys()})
    return r, hashlib.sha256(json.dumps(sorted(r.items())).encode()).hexdigest()[:12]
name = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"
def logits(m, b): 
    m.eval(); os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    with torch.no_grad(): return m(**{k: v.to("cuda") if hasattr(v, "to") else v for k, v in b.items() if k != "labels"}).logits.float()
model, tok = FastVisionModel.from_pretrained(name, load_in_4bit=False, dtype=torch.float32)
raw = sorted((k, list(v.shape)) for k, v in model.state_dict().items()); model.save_pretrained(D + "/plain"); tok.save_pretrained(D + "/plain")
model = FastVisionModel.get_peft_model(model, r=4, lora_alpha=4, lora_dropout=0, bias="none", random_state=0, target_modules=["q_proj", "v_proj", "qkv", "linear_fc1", "linear_fc2"])
FastVisionModel.for_training(model); b = batch(model, tok, 128, 96); opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
for _ in range(3): loss_of(model, b).backward(); opt.step(); opt.zero_grad()
want = logits(model, b); model.save_pretrained(D + "/adapter"); tok.save_pretrained(D + "/adapter"); model.save_pretrained_merged(D + "/merged", tok, save_method="merged_16bit")
again, _ = FastVisionModel.from_pretrained(D + "/adapter", load_in_4bit=False, dtype=torch.float32); la = logits(again, b)
merged, _ = FastVisionModel.from_pretrained(D + "/merged", load_in_4bit=False, dtype=torch.float32); lm = logits(merged, b)
k = {x: keys(D + "/" + x) for x in ("plain", "adapter", "merged")}; rel = lambda x: float((x - want).abs().max() / want.abs().max())
print("SAVE", json.dumps(dict(state_dict=hashlib.sha256(json.dumps(raw).encode()).hexdigest()[:12], files={x: [len(v[0]), v[1]] for x, v in k.items()}, merged_equals_plain_layout=k["plain"][0] == k["merged"][0], reload_adapter_rel=rel(la), reload_merged_rel=rel(lm), matmul_again=info(again), matmul_merged=info(merged))), flush=True)
