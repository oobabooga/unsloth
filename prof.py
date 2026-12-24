"""Where the step time goes, off against new: python prof.py bf16|4bit 0|1(dropout) images|text"""
import os, sys, collections, torch
bits, drop, what = sys.argv[1], int(sys.argv[2]), sys.argv[3]; sys.argv = ["x", "none"]
k = {"__name__": "kit"}; exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_first.py")).read().split("a = sys.argv\n")[0], "lora_first.py", "exec"), k)
from torch.profiler import profile, ProfilerActivity as A
model, tok = k["build"](bits, 0, 0.05 if drop else 0.0); coll = k["UnslothVisionDataCollator"](model, tok); ids = torch.randint(1000, 9000, (2, 1024), device="cuda")
b = k["move"](coll(k["rows"]("test[:8]"))) if what == "images" else dict(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids))
def step():
    with torch.autocast("cuda", torch.bfloat16): loss = model(**b).loss
    loss.backward(); model.zero_grad(set_to_none=True); torch.cuda.synchronize()
calls = collections.Counter(); layers = [m for n, m in model.named_modules() if hasattr(m, "lora_A") and "visual" in n]
for name in ("off", "new", "off", "new"):
    k["switch"](model, name == "new"); [step() for _ in range(6)]
    if name not in calls:  # forwards per vision LoRA layer: counted on the class call, so no hook makes the new route step aside
        cls = type(layers[0]); fwd = cls.forward; n = [0]
        def counted(self, *a, **kw): n[0] += 1; return fwd(self, *a, **kw)
        cls.forward = counted; step(); cls.forward = fwd; calls[name] = n[0]; print("PROF_CALLS", name, "forwards of LoRA layers per step", n[0], "vision layers", len(layers), flush=True); step(); continue
    with profile(activities=[A.CPU, A.CUDA]) as p: step()
    ev = [e for e in p.key_averages()]; dev = lambda e: getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
    print("PROF_SUM", name, bits, "dropout", drop, what, "device ms %.1f" % (sum(map(dev, ev)) / 1e3), "cpu ms %.1f" % (sum(e.self_cpu_time_total for e in ev) / 1e3))
    for e in sorted(ev, key=dev, reverse=True)[:16]: print("PROF", name, "%-60s n %5d dev %8.2f ms cpu %8.2f ms" % (e.key[:60], e.count, dev(e) / 1e3, e.self_cpu_time_total / 1e3), flush=True)
sys.stdout.flush(); os._exit(0)
