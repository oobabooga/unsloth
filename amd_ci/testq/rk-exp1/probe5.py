# probe5.py: one training step without a trainer: loss and LoRA gradients compiled, eager, and on the CPU in 32 bit. DIG lines
import copy, torch
FULL = [False]
def P(*a): print("DIG", *a, flush = True)
def grads(m, ids, eager, seed = 3, noise = None):
    m.train(); m.zero_grad(set_to_none = True); torch.manual_seed(seed); torch.compiler.set_stance("force_eager" if eager else "default")
    h = None
    if noise is not None:   # the embeddings off by at most one rounding step of bf16: what does this model make of pure rounding?
        g = torch.Generator(ids.device).manual_seed(noise); h = m.get_input_embeddings().register_forward_hook(lambda _, i, o: o * (1 + (torch.randint(0, 3, o.shape, generator = g, device = o.device) - 1).to(torch.float32) * 2**-8).to(o.dtype))
    try:
        dev = ids.device.type
        with torch.autocast(dev, dtype = torch.bfloat16, enabled = dev == "cuda" and not FULL[0]): out = m(input_ids = ids, labels = ids.clone())
        out.loss.backward()
    finally: torch.compiler.set_stance("default"); h.remove() if h is not None else None
    return float(out.loss.detach()), {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}
def near(a, b):
    x, y = a[1], b[1]; k = sorted(set(x) & set(y)); c = {n: float(torch.nn.functional.cosine_similarity(x[n].flatten(), y[n].flatten(), 0)) for n in k if float(y[n].abs().max()) > 0 and float(x[n].abs().max()) > 0}; u, v = torch.cat([x[n].flatten() for n in k]), torch.cat([y[n].flatten() for n in k]); low = sorted(c.items(), key = lambda z: z[1])[:4]
    return dict(loss = (round(a[0], 5), round(b[0], 5)), cosine = round(float(torch.nn.functional.cosine_similarity(u.double(), v.double(), 0)), 7), gap = float((u - v).norm() / v.norm().clamp_min(1e-30)), norms = (round(float(u.norm()), 5), round(float(v.norm()), 5)), only = (len(set(x) - set(y)), len(set(y) - set(x))), lowest = [(n.split("layers.")[-1][:60], round(z, 4)) for n, z in low], tensors = len(k))
def run(m, F, L, finish, card, vocab):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.requires_grad and ("lora_B" in n or "lora_embedding_B" in n): p.normal_(0, 0.01, generator = torch.Generator(p.device).manual_seed(5))
    FULL[0] = not any(p.dtype in (torch.bfloat16, torch.float16) for p in m.parameters()); P("dtypes", sorted({str(p.dtype) for p in m.parameters()}), "all in 32 bit, no autocast:", FULL[0])
    F.for_training(m); g = torch.Generator().manual_seed(7); dev = "cuda" if card else "cpu"; ref = None
    if not any(hasattr(p, "quant_state") or p.dtype == torch.uint8 for p in m.parameters()):
        try: ref = copy.deepcopy(m).to("cpu").float(); [setattr(x, "gradient_checkpointing", False) for x in ref.modules() if hasattr(x, "gradient_checkpointing")]; [x.__dict__.pop("_gradient_checkpointing_func", None) for x in ref.modules()]
        except Exception as e: P("no CPU copy", type(e).__name__, str(e)[:150])
    for length in (128, 200):
        ids = torch.randint(10, vocab, (2, length), generator = g).to(dev); a, b, a2, b2 = grads(m, ids, False), grads(m, ids, True), grads(m, ids, False), grads(m, ids, True)
        P(length, "compiled twice", near(a, a2)); P(length, "eager twice", near(b, b2)); P(length, "compiled against eager", near(a, b))
        for k in (11, 12): P(length, f"CONTROL eager against eager with rounding noise {k}", near(grads(m, ids, True, noise = k), b))
        P(length, "CONTROL compiled against compiled with rounding noise", near(grads(m, ids, False, noise = 11), a))
        if ref is not None: c = grads(ref, ids.cpu(), True); P(length, "compiled against the CPU in 32 bit", near(a, c)); P(length, "eager against the CPU in 32 bit", near(b, c))
    finish(ok = True)
