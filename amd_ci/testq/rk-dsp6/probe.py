# probe.py: does a loaded model give the same answer at every call? No training, no LoRA. The first module whose output changes; the same with the free card memory filled with a value before each call
import os, torch
def top(a, b): return round(float((a.float() - b.float()).abs().max()), 5) if a.shape == b.shape else "shape"
def P(*a): print("DIG", *a, flush = True)
def poison(value, card):   # freed blocks of both pools of the allocator hold this value afterwards
    if not card: return
    torch.cuda.synchronize(); torch.cuda.empty_cache(); free = torch.cuda.mem_get_info()[0]; n = min(60, max(1, int(free * 0.6) // (20 * 2**20)))
    keep = [torch.full((k,), value, device = "cuda", dtype = torch.float32) for k in [128] * 200 + [2048] * 200 + [32768] * 100 + [131072] * 100 + [5 * 2**20] * n]; torch.cuda.synchronize(); del keep
def call(m, ids, record = None):
    hs = []
    if record is not None:
        def hook(n):
            def f(_, i, o):
                for part, value in (("in", i), ("out", o)):
                    for j, t in enumerate(value if isinstance(value, (tuple, list)) else [value]):
                        if isinstance(t, torch.Tensor): record.setdefault(f"{n}.{part}{j}", t.detach().cpu().clone())
            return f
        hs = [x.register_forward_hook(hook(n)) for n, x in m.named_modules() if n]
    try:
        with torch.no_grad(): return m(input_ids = ids).logits.float().cpu()
    finally: [h.remove() for h in hs]
def same(a, b): return a.shape == b.shape and torch.equal(torch.nan_to_num(a) if a.is_floating_point() else a, torch.nan_to_num(b) if b.is_floating_point() else b)
def steps(out): return [top(o, out[0]) for o in out]
def series(m, card, tag, vocab):
    g = torch.Generator().manual_seed(7); bad_any = False
    for length in (32, 200, 33):
        ids = torch.randint(10, vocab, (1, length), generator = g).to("cuda" if card else "cpu"); out = [call(m, ids) for _ in range(20)]; s = steps(out); bad_any |= any(s)
        P(tag, length, "20 calls, compiled:", "steady" if not any(s) else s, "size", round(float(out[0].abs().max()), 3), "positions off", [int(((o - out[0]).abs().amax(-1) > 0).sum()) for o in out if top(o, out[0])][:6])
        torch.compiler.set_stance("force_eager")
        try:
            eager = [call(m, ids) for _ in range(20)]; s = steps(eager); bad_any |= any(s); P(tag, length, "20 calls, eager:", "steady" if not any(s) else s, "against compiled", top(eager[0], out[0]))
            runs = []
            for _ in range(20): r = {}; runs.append((r, call(m, ids, r)))
            first = runs[0][0]; seen = {}
            for i, (r, z) in enumerate(runs[1:], 1):
                bad = [k for k in first if k in r and not same(r[k], first[k])]
                if bad or top(z, runs[0][1]): seen.setdefault((tuple(bad[:5]), len(bad)), []).append((i, top(z, runs[0][1]), top(r[bad[0]], first[bad[0]]) if bad else None))
            bad_any |= bool(seen); P(tag, length, "by module:", "steady" if not seen else "", *[f"\n   calls {v[:6]} first {k[0]} of {k[1]}" for k, v in seen.items()][:6])
            for value in (0.0, 7.0, float("nan"), float("nan")):
                poison(value, card); r = {}; z = call(m, ids, r); bad = [k for k in first if k in r and not same(r[k], first[k])]
                P(tag, length, f"free memory = {value}: logits", top(z, runs[0][1]), "nan in logits", int(torch.isnan(z).sum()), "first", bad[:5], "of", len(bad)); bad_any |= bool(bad)
        finally: torch.compiler.set_stance("default")
        for value in (0.0, 7.0, float("nan")): poison(value, card); z = call(m, ids); P(tag, length, f"free memory = {value}, compiled: logits", top(z, out[0]), "nan", int(torch.isnan(z).sum()))
    return bad_any
def run(m, F, d, KW, L, finish, card, vocab):
    F.for_inference(m); P("switches", {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH_DSV41", "UNSLOTH_MOE", "UNSLOTH_SPARSE"))}); a = series(m, card, "first load", vocab)
    m2, _ = F.from_pretrained(d, max_seq_length = L, **KW); F.for_inference(m2); b = series(m2, card, "second load", vocab)
    g = torch.Generator().manual_seed(9); ids = torch.randint(10, vocab, (1, 32), generator = g).to("cuda" if card else "cpu"); mix = [(top(call(m, ids), call(m2, ids))) for _ in range(10)]; P("both models, the same input, ten times:", mix)
    try: from unsloth.models.deepseek_v41.modeling import DSV41_STATS; P("counts", {k: v for k, v in DSV41_STATS.items() if v})
    except Exception as e: P("no counts", type(e).__name__)
    finish(ok = True, steady = not (a or b or any(mix)))
