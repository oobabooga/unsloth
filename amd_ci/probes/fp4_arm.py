import json, os, subprocess, sys, time
BASE, HEAD = "709390bfde05f9acec8ad5e829cf2fbea90a1d98", os.environ.get("HEAD_SHA") or sys.argv[1]
if len(sys.argv) > 2 and sys.argv[2] == "arm":
    mode, fmt = sys.argv[3], sys.argv[4]
    import unsloth, torch
    from unsloth.kernels import utils as U, nvfp4 as NV, fast_lora as FL
    from unsloth.models import mxfp4_compressed_linear as MX
    print("tree", unsloth.__file__, flush=True)
    cnt = {}
    if mode == "train":
        for o, n in ((MX.Mxfp4PackedState, "lora_first"), (MX.Mxfp4PackedState, "dgrad_accum"), (MX.Mxfp4PackedState, "matmul")):
            f = getattr(o, n, None)
            if f is None: continue
            def w(*a, _f=f, _n=n, **k):
                if not torch.compiler.is_compiling(): cnt[_n] = cnt.get(_n, 0) + 1
                return _f(*a, **k)
            setattr(o, n, w)
        from unsloth import FastLanguageModel
        kw = dict(load_in_4bit=False) if fmt == "bf16" else dict(load_in_4bit=fmt)
        m, tok = FastLanguageModel.from_pretrained(os.environ.get("FP4_MODEL","unsloth/Qwen3-1.7B"), max_seq_length=1024, dtype=torch.bfloat16, **kw)
        m = FastLanguageModel.get_peft_model(m, r=16, lora_alpha=16, lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407,
             target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
        print("base layer", type(m.base_model.model.model.layers[0].self_attn.q_proj.base_layer).__name__)
        from datasets import load_dataset
        t = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train[:4000]")["text"])
        ids = tok(t, return_tensors="pt").input_ids[0]
        ids = ids[: (len(ids) // 1024) * 1024].view(-1, 1024).cuda()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4, weight_decay=0)
        L, G, T = [], [], []
        m.train()
        for s in range(20):
            if s == 4: torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            b = ids[4 * s : 4 * s + 4]
            loss = m(input_ids=b, labels=b).loss
            loss.backward()
            G.append(round(float(torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)), 4))
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); T.append(time.perf_counter() - t0); L.append(round(loss.item(), 4))
        r = dict(loss=L, grad=G, step_s=round(sorted(T[4:])[8], 4), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3), calls=cnt)
        ops = [f for f in ("nvfp4_linear_add",) if hasattr(NV, f)]
        r["has"] = ops
    else:
        g = torch.Generator().manual_seed(3); N, K = 2048, 2048
        P = lambda t: torch.nn.Parameter(t.cuda(), requires_grad=False)
        packed = P(torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, generator=g))
        if fmt == "mxfp4": st = MX.Mxfp4PackedState(packed, P(torch.randint(118, 122, (N, K // 32), dtype=torch.uint8, generator=g)), torch.bfloat16); dense = st.dequantize()
        else:
            st = U.NVFP4QuantState(P(torch.rand(N, K // 16, generator=g) + .5), P(torch.tensor([64.])), (N, K)); dense = NV.nvfp4_dequantize(packed, st.scale, st.global_scale)
        A = torch.randn(16, K, generator=g).cuda(); B = torch.randn(N, 16, generator=g).cuda()
        B *= 0.0002 * dense.float().norm() / (B @ A).norm()
        A, B = (torch.nn.Parameter(t.bfloat16()) for t in (A, B))
        fwd = lambda x: FL._apply(FL.LoRA_W, x, packed, st, A, B, 1.0)
        inf = lambda x: U.matmul_lora(x, packed, st, A, B, 1.0)
        r = {}
        for M in (1, 16, 64, 256, 4096):
            x = torch.randn(1, M, K, generator=g).cuda().bfloat16()
            for comp in (False, True):
                torch._dynamo.reset()
                f, i = (torch.compile(fwd), torch.compile(inf)) if comp else (fwd, inf)
                def step():
                    X = x.clone().requires_grad_(); y = f(X); return y, torch.autograd.grad(y, (X, A, B), torch.ones_like(y))
                def tm(q, n=200):
                    for _ in range(10): q()
                    v = []
                    for _ in range(5):
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        for _ in range(n // 5): q()
                        torch.cuda.synchronize(); v.append((time.perf_counter() - t0) / (n // 5) * 1e6)
                    return round(sorted(v)[2], 1)
                def pred():
                    with torch.no_grad(): return i(x)
                y, gr = step()
                xf = x[0].double(); d = dense.double(); ex = xf @ d.t(); lo = (xf @ A.double().t()) @ B.double().t()
                kept = float(((y[0].detach().double() - ex) * lo).sum() / lo.square().sum())
                r[f"M{M}_{'comp' if comp else 'eager'}"] = dict(fwd_bwd_us=tm(step), nograd_us=tm(pred), kept=round(kept, 3),
                    err=round(float((y[0].detach().double() - ex - lo).norm() / ex.norm()), 6), grads=[round(float(v.float().norm()), 5) for v in gr])
    print("RESULT " + json.dumps(dict(mode=mode, fmt=fmt, arm=os.environ["ARM"], **r)), flush=True)
    sys.exit()
def sh(c, **k): print("$", c, flush=True); return subprocess.run(c, shell=True, **k).returncode
W = os.getcwd()
sh("git clone -q --filter=blob:none https://github.com/unslothai/unsloth src_head; git clone -q src_head src_base; cd src_base && git remote set-url origin https://github.com/unslothai/unsloth")
for n, s in (("base", BASE), ("head", HEAD)): assert sh(f"cd src_{n} && git fetch -q origin {s} && git checkout -q {s} && git log --oneline -1") == 0
me = os.path.abspath(__file__); rows = []; bad = 0
def arm(a, m, f):
    global bad
    e = dict(os.environ, ARM=a, PYTHONPATH=f"{W}/src_{a}", UNSLOTH_LORA_BASE_INT8="0", UNSLOTH_COMPILE_LOCATION=f"cc_{a}")
    p = subprocess.run([sys.executable, me, HEAD, "arm", m, f], env=e, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    k = [l for l in p.stdout.splitlines() if l.startswith(("RESULT", "tree", "base layer"))]
    print(a, m, f, "rc", p.returncode, *k, sep="\n", flush=True)
    if p.returncode or f"src_{a}" not in p.stdout: bad += 1; print(p.stdout[-4000:], flush=True)
for f in ("mxfp4", "nvfp4"):
    for a in ("base", "head", "head", "base"): arm(a, "kernel", f)
arm("head", "train", "bf16")
for f in ("mxfp4", "nvfp4"):
    for a in ("base", "head", "head", "base"): arm(a, "train", f)
T = "tests/test_nvfp4_lora.py tests/test_mxfp4_compressed_linear.py tests/test_mxfp4_packed_low_memory.py tests/test_nvfp4_autocast_callers.py tests/test_onthefly_fp4.py"
for a in ("base", "head"):
    x = " tests/test_fp4_lora_rounded_once.py" if a == "head" else ""
    sh(f"cd src_{a} && PYTHONPATH=. timeout 1500 {sys.executable} -m pytest -o addopts= {T}{x} -q -p no:cacheprovider 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | cut -c1-220")
print("BAD", bad); sys.exit(bool(bad))
