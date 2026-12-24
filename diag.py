"""Where the extra step time of the LoRA-first route comes from. python diag.py 4bit|bf16 [dropout] [micro]
lines: D_ROWS, D_LAUNCH, D_GEMM, D_LAYER, D_STEP (arms by layer group), D_PROF_SUM, D_PROF, D_OK"""
import os, sys, time, json, statistics as st, collections
argv = sys.argv; sys.argv = ["x", "none"]
H = os.path.dirname(os.path.abspath(__file__)); k = {"__name__": "kit"}
exec(compile(open(os.path.join(H, "lora_first.py")).read().split("a = sys.argv\n")[0], "lora_first.py", "exec"), k)
import torch
FL, out, DEV, TINY, DT = k["FL"], k["out"], k["DEV"], k["TINY"], torch.bfloat16
bits, drop = argv[1], "dropout" in argv
cuda = DEV == "cuda"; sync = torch.cuda.synchronize if cuda else (lambda: None)
R = 3 if TINY else 30
model, tok = k["build"](bits, dropout=0.05 if drop else 0.0); coll = k["UnslothVisionDataCollator"](model, tok); data = k["rows"]("test[:64]")
img = k["move"](coll(data[: 2 if TINY else 8])); n = 32 if TINY else 1024; ids = torch.randint(1000, 1100 if TINY else 9000, (2, n), device=DEV)
batches = {"images": img, "text": dict(input_ids=ids, labels=ids, attention_mask=torch.ones_like(ids))}
rows = int(img["pixel_values"].shape[0]); out("D_ROWS", bits=bits, dropout=drop, vision_rows=rows, text_rows=int(img["input_ids"].numel()), torch=torch.__version__, card=torch.cuda.get_device_name(0) if cuda else "cpu", wsl="microsoft" in os.uname().release.lower(), cpus=os.cpu_count())

def clock(f, n=R, reps=5):  # (cpu us per call until the call returns, us per call until the device is done)
    f(); f(); sync(); a, b = [], []
    for _ in range(reps):
        t = time.perf_counter(); [f() for _ in range(n)]; c = time.perf_counter(); sync(); d = time.perf_counter(); a.append(1e6 * (c - t) / n); b.append(1e6 * (d - t) / n)
    return round(st.median(a), 1), round(st.median(b), 1)

def micro():
    t = torch.ones(16, device=DEV); c, d = clock(lambda: t.add_(1), n=R * 60); out("D_LAUNCH", what="add_ on 16 numbers", cpu_us=c, done_us=d)
    e = lambda *s: torch.randn(*s, device=DEV, dtype=DT) * 0.02
    for name, r_, K, N in (("qkv", rows, 1024, 3072), ("proj", rows, 1024, 1024), ("fc1", rows, 1024, 4096), ("fc2", rows, 4096, 1024), ("text_q", 2048, 2048, 2048), ("text_up", 2048, 2048, 6144)):
        if TINY: K, N = K // 32, N // 32
        X, W, dY, A, B, b = e(r_, K), e(N, K), e(r_, N), e(16, K), e(N, 16), e(N); Wt = W.t(); o, g = e(r_, N), e(r_, K); XA = X @ A.t(); yB = dY @ B; X3 = X.view(1, r_, K)
        fs = dict(mm=lambda: X @ Wt, addmm_beta1=lambda: o.addmm_(X, Wt), addmm_bias=lambda: torch.addmm(b, X, Wt), linear3d_bias=lambda: torch.nn.functional.linear(X3, W, b), lora_beta0=lambda: o.addmm_(XA, B.t(), beta=0, alpha=1.0), lora_beta1=lambda: torch.addmm(o, XA, B.t()), XA=lambda: X @ A.t(),
                  back_mm=lambda: dY @ W, back_addmm_beta1=lambda: g.addmm_(dY, W), dA=lambda: X.t() @ yB, dB=lambda: XA.t() @ dY, bias_add=lambda: o + b)
        out("D_GEMM", layer=name, rows=r_, K=K, N=N, done_us={q: clock(f)[1] for q, f in fs.items()})
    k["switch"](model, True); layers = [(q, m) for q, m in model.named_modules() if hasattr(m, "lora_A") and ("blocks.3." in q or "blocks.0." in q or "layers.3." in q)][-11:]
    for q, m in layers:
        vis = "visual" in q; K = m.base_layer.in_features; r_ = rows if vis else 2048; hook = m.base_layer.__dict__.get("_unsloth_fused_lora_forward")
        if hook is None: continue
        res = {}
        for rr in (r_, 16):
            x = e(rr, K) if vis else e(2, rr // 2, K)
            for arm in ("off", "new", "off", "new"):
                m.base_layer.__dict__.pop("_unsloth_fused_lora_forward", None)
                if arm == "new": m.base_layer.__dict__["_unsloth_fused_lora_forward"] = hook
                def fwd():
                    with torch.no_grad(), torch.autocast(DEV, DT): m(x)
                xg = x.clone().requires_grad_(True)
                with torch.autocast(DEV, DT): dy = torch.randn_like(m(xg))
                def both():
                    with torch.autocast(DEV, DT): y = m(xg)
                    y.backward(dy); xg.grad = None
                res["%d %s" % (rr, arm)] = dict(fwd=clock(fwd), fwd_bwd=clock(both))
            m.zero_grad(set_to_none=True)
        out("D_LAYER", name=".".join(q.split(".")[-4:]), cpu_done_us=res)
    if cuda and bits == "4bit":
        from unsloth.kernels.utils import fast_dequantize
        for q, m in layers:
            w = m.base_layer.weight
            if hasattr(w, "quant_state"): out("D_DECODE", name=".".join(q.split(".")[-4:]), ours_us=clock(lambda: fast_dequantize(w, w.quant_state))[1], ours_t_us=clock(lambda: fast_dequantize(w.t(), w.quant_state))[1])

GROUPS = {"off": (), "off2": (), "new": ("attn", "mlp", "text"), "attn": ("attn",), "mlp": ("mlp",), "text": ("text",)}
def group(q): return ("mlp" if ".mlp." in q else "attn") if "visual" in q else "text"
NAMED = [(q, m) for q, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
def arm(name):
    k["switch"](model, True); N = collections.Counter()
    for q, m in NAMED:
        d = m.base_layer.__dict__
        if d.get("_unsloth_fused_lora_forward") is FL.lora_first_peft_forward:
            if group(q) in GROUPS[name]: N[group(q)] += 1
            else: d.pop("_unsloth_fused_lora_forward")
    return dict(N)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
def step(b):
    sync(); t = time.perf_counter()
    with torch.autocast(DEV, DT): loss = model(**b).loss
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); c = time.perf_counter(); sync(); return time.perf_counter() - t, c - t

def steps(shape, names, rounds):
    b = batches[shape]; T, C, M = {}, {}, {}
    for a in names: M[a] = arm(a); [step(b) for _ in range(1 if TINY else 6)]
    for i in range(rounds):
        for a in names if i % 2 == 0 else names[::-1]:
            arm(a); step(b); step(b); got = [step(b) for _ in range(2 if TINY else 8)]
            T.setdefault(a, []).append(st.median(t for t, _ in got)); C.setdefault(a, []).append(st.median(c for _, c in got))
    ref = st.median(T["off"] + T["off2"])
    for a in names: out("D_STEP", bits=bits, dropout=drop, batch=shape, arm=a, marked=M[a], ms=round(1e3 * st.median(T[a]), 2), cpu_ms=round(1e3 * st.median(C[a]), 2), vs_off=round(st.median(T[a]) / ref, 4), blocks=[round(1e3 * t, 1) for t in T[a]])

def prof(shape):
    from torch.profiler import profile, ProfilerActivity as A
    b = batches[shape]
    for a in ("off", "new"):
        arm(a); [step(b) for _ in range(3)]
        with profile(activities=[A.CPU] + ([A.CUDA] if cuda else [])) as p: step(b)
        ev = p.key_averages(); dev = lambda e: getattr(e, "self_device_time_total", 0) or 0
        ker = [e for e in ev if e.self_cpu_time_total == 0 and dev(e) > 0]; ops = [e for e in ev if e.self_cpu_time_total > 0]
        out("D_PROF_SUM", bits=bits, dropout=drop, batch=shape, arm=a, kernels=sum(e.count for e in ker), kernel_ms=round(sum(map(dev, ker)) / 1e3, 2), cpu_ms=round(sum(e.self_cpu_time_total for e in ops) / 1e3, 1))
        for e in sorted(ker, key=dev, reverse=True)[:14]: print("D_PROF kernel", a, "%-72s n %5d %8.2f ms" % (e.key[:72], e.count, dev(e) / 1e3), flush=True)
        for e in sorted(ops, key=lambda e: e.self_cpu_time_total, reverse=True)[:22]: print("D_PROF cpu", a, "%-60s n %5d %8.2f ms" % (e.key[:60], e.count, e.self_cpu_time_total / 1e3), flush=True)

if "micro" in argv: micro()
steps("images", ["off", "new", "attn", "mlp"] + (["text"] if bits == "4bit" else []) + ["off2"], 2 if TINY else 6)
steps("text", ["off", "new", "off2"], 2 if TINY else 4)
prof("images")
out("D_OK", bits=bits, dropout=drop); sys.stdout.flush(); os._exit(0)
