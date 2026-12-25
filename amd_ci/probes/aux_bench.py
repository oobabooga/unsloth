"""aux_bench.py: MoE balancing loss on a card. Transformers 5.27's per-layer loop, compiled as Unsloth's module does and uncompiled, against the statistics form.
Prints build seconds, step ms (median of 60), peak MB above the router logits, loss."""
import os, sys, time, json, statistics, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lbl527, auxnew, auxloop
import torch._inductor.config as IC
OPT = {"epilogue_fusion": True, "shape_padding": True, "triton.cudagraphs": False}
SCALE = 1e-3 if torch.cuda.is_bf16_supported(including_emulation = False) else 64.0   # float16 trains with a loss scale
print("CARD", torch.cuda.get_device_name(0), torch.__version__, flush = True)
def make(L, T, E, dt): g = torch.Generator("cuda").manual_seed(0); return tuple((torch.randn(T, E, device = "cuda", generator = g) * 2).to(dt).requires_grad_() for _ in range(L))
def one(fn, gates, E, k, mask):
    for g in gates: g.grad = None
    with torch.autocast('cuda', dtype = gates[0].dtype): out = fn(gates, E, k, mask)
    (out * SCALE).backward(); return out.detach()
for L, T, E, k in ((8, 2048, 256, 8), (40, 2048, 256, 8), (40, 8192, 256, 8)):
    for masked in (True, False):
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation = False) else torch.float16
        mask = torch.ones(1, T, dtype = torch.long, device = "cuda") if masked else None
        if masked: mask[0, :100] = 0
        ref = None; gates = make(L, T, E, dt); leaves = tuple(g.detach().float().requires_grad_() for g in gates); auxnew.loss(leaves, E, k, mask).mul(SCALE).backward(); true = [g.grad.clone() for g in leaves]; del leaves
        for name in ("compiled", "new", "new", "compiled"):
            gates = make(L, T, E, dt)
            fn = {"compiled": torch.compile(lbl527.load_balancing_loss_func, dynamic = True, fullgraph = True, options = OPT) if ref is None or name == "compiled" else None, "loop": auxloop.loss, "new": auxnew.loss}[name]
            torch.cuda.synchronize(); t = time.time(); first = one(fn, gates, E, k, mask).item(); torch.cuda.synchronize(); build = time.time() - t
            grad = [g.grad.float().clone() for g in gates]
            if ref is None: ref = (first, grad)
            dg = max(((a - b).norm() / b.norm()).item() for a, b in zip(grad, true)); del grad
            ms = []; cpu = []
            for _ in range(60):
                torch.cuda.synchronize(); t = time.perf_counter(); one(fn, gates, E, k, mask); c = time.perf_counter(); torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1e3); cpu.append((c - t) * 1e3)
            for g in gates: g.grad = None
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); b = torch.cuda.memory_allocated(); one(fn, gates, E, k, mask); peak = (torch.cuda.max_memory_allocated() - b) / 2**20
            for g in gates: g.grad = None
            b = torch.cuda.memory_allocated(); 
            with torch.autocast('cuda', dtype = dt): out = fn(gates, E, k, mask)
            held = (torch.cuda.memory_allocated() - b) / 2**20; del out
            print("AUX", json.dumps(dict(arm = name, layers = L, tokens = T, masked = masked, first_s = round(build, 2), step_ms = round(statistics.median(ms), 2), call_ms = round(statistics.median(cpu), 2), peak_mb = round(peak, 1), held_mb = round(held, 1), loss = first, grad_error_vs_fp32 = round(dg, 6))), flush = True)
print("ALLDONE", flush = True)
