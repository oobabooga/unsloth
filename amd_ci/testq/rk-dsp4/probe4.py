# probe4.py: compiled against eager: where do the answers part, which is nearer to the CPU in 32 bit, and is it only routing that flips? DIG4 lines
import copy, os, torch
def P(*a): print("DIG", *a, flush = True)
def top(a, b): return float((a.float() - b.float()).abs().max()) if a.shape == b.shape else float("nan")
def tensors(o): return [t for t in (o if isinstance(o, (tuple, list)) else [o]) if isinstance(t, torch.Tensor)]
def call(m, ids, eager, record = None, force = None):
    hs = []
    def hook(n):
        def f(_, i, o):
            if force is not None and n in force: o = force[n]; return o
            if record is not None and n not in record: record[n] = ([t.detach().clone() for t in tensors(i)], o if not isinstance(o, torch.Tensor) else o.detach().clone())
        return f
    hs = [x.register_forward_hook(hook(n)) for n, x in m.named_modules() if n]; torch.compiler.set_stance("force_eager" if eager else "default")
    try:
        with torch.no_grad(): return m(input_ids = ids).logits.float().cpu()
    finally: torch.compiler.set_stance("default"); [h.remove() for h in hs]
def far(a, b): d = (a - b).abs(); return dict(max = round(float(d.max()), 4), mean = round(float(d.mean()), 5), top1 = round(float((a.argmax(-1) == b.argmax(-1)).float().mean()), 3))
def run(m, F, d, KW, L, finish, card, vocab):
    F.for_inference(m); g = torch.Generator().manual_seed(7); dev = "cuda" if card else "cpu"; ref = None
    if not any(hasattr(p, "quant_state") or p.dtype == torch.uint8 for p in m.parameters()):
        try: ref = copy.deepcopy(m).to("cpu").float(); P("CPU copy", next(ref.parameters()).dtype)
        except Exception as e: P("no CPU copy", type(e).__name__, str(e)[:150])
    for length in (32, 200, 33):
        ids = torch.randint(10, vocab, (1, length), generator = g).to(dev); A, B = {}, {}; plain = call(m, ids, False); plain_e = call(m, ids, True); a = call(m, ids, False, A); b = call(m, ids, True, B)
        P(length, "compiled against eager", far(plain, plain_e), "hooks change compiled by", round(top(plain, a), 4), "eager by", round(top(plain_e, b), 4), "modules seen", len(A), len(B)); rows = []
        for n in A:
            if n not in B: continue
            i = [top(x, y) for x, y in zip(A[n][0], B[n][0]) if x.shape == y.shape]; oa, ob = tensors(A[n][1]), tensors(B[n][1]); o = [(top(x, y) if x.is_floating_point() else int((x != y).sum()), "float" if x.is_floating_point() else f"of {x.numel()}", round(float(y.float().abs().max()), 4)) for x, y in zip(oa, ob) if x.shape == y.shape]
            if any(i) or any(x[0] for x in o): rows.append((n, [round(x, 7) for x in i], [(round(x[0], 7), *x[1:]) for x in o]))
        P(length, "first modules that differ (input difference, output difference, kind, size):"); [print("   ", *r, flush = True) for r in rows[:14]]; lay = [r for r in rows if r[0].split(".")[-1].isdigit()]; P(length, "layers:", [(r[0].split(".")[-1], [round(x[0], 5) for x in r[2]]) for r in lay]); P(length, "router picks that differ:", [(r[0].split("layers.")[-1], [x for x in r[2] if x[1] != "float"]) for r in rows if any(x[1] != "float" for x in r[2])][:14])
        keep = {n: v[1] for n, v in B.items() if n.endswith("mlp.gate") or n.endswith(".indexer")}; f1 = call(m, ids, False, None, keep); f2 = call(m, ids, True, None, keep); P(length, "with the router and indexer picks of the eager run in both:", far(f1, f2), "pinned", len(keep))
        if ref is not None:
            C = {}; c = call(ref, ids.cpu(), True, C); P(length, "against the CPU in 32 bit: compiled", far(plain, c), "eager", far(plain_e, c)); kc = {n: type(v[1])(t.to(dev) if isinstance(t, torch.Tensor) else t for t in v[1]) if isinstance(v[1], tuple) else v[1].to(dev) for n, v in C.items() if n.endswith("mlp.gate") or n.endswith(".indexer")}
            P(length, "the same with the CPU's picks: compiled", far(call(m, ids, False, None, kc), c), "eager", far(call(m, ids, True, None, kc), c))
    finish(ok = True)
