"""Who calls the first vision LoRA layer, off against new: python who.py bf16|4bit 0|1(dropout)"""
import os, sys, traceback, torch
bits, drop = sys.argv[1], int(sys.argv[2]); sys.argv = ["x", "none"]
k = {"__name__": "kit"}; exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_first.py")).read().split("a = sys.argv\n")[0], "lora_first.py", "exec"), k)
model, tok = k["build"](bits, 0, 0.05 if drop else 0.0); coll = k["UnslothVisionDataCollator"](model, tok); b = k["move"](coll(k["rows"]("test[:8]")))
def step():
    with torch.autocast("cuda", torch.bfloat16): loss = model(**b).loss
    loss.backward(); model.zero_grad(set_to_none=True)
L = [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and "visual" in n]; cls = type(L[0][1]); fwd = cls.forward
for name in ("off", "new"):
    k["switch"](model, name == "new"); [step() for _ in range(3)]; seen = {}
    def counted(self, x, *a, **kw):
        seen.setdefault(id(self), []).append((torch.is_grad_enabled(), x.requires_grad, type(x).__name__, [f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in traceback.extract_stack()[:-1] if "threading" not in f.filename][-26:])); return fwd(self, x, *a, **kw)
    cls.forward = counted; step(); cls.forward = fwd
    for n, m in L[:1] + L[40:41]:
        print("WHO", name, "dropout", drop, n, "calls", len(seen.get(id(m), [])), "base", type(m.base_layer).__name__)
        for g, r, t, s in seen.get(id(m), []): print("WHO   grad", g, "x.requires_grad", r, t, " < ".join(reversed(s)))
sys.stdout.flush(); os._exit(0)
