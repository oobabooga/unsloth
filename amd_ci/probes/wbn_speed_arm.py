"""speed_arm.py ARM(real|ours|ref) KIND(train|kern|logits) OUT : one process, one measurement."""
import json, os, sys, time, hashlib
arm, kind, out = sys.argv[1:4]
os.environ["UNSLOTH_BNB_SHIM"] = "0" if arm == "real" else "1"
from unsloth import FastLanguageModel
import torch, bitsandbytes as bnb
R = dict(arm = arm, kind = kind, bnb = bnb.__version__, shim = bool(getattr(bnb, "__unsloth_shim__", False)), torch = torch.__version__, gpu = torch.cuda.get_device_name(0)); assert R["shim"] == (arm != "real")
sync = torch.cuda.synchronize
NAME = "unsloth/Qwen3-0.6B-unsloth-bnb-4bit"
def load():
    torch.manual_seed(0); return FastLanguageModel.from_pretrained(NAME, max_seq_length = 1024, load_in_4bit = True)
if kind == "train":
    m, tok = load()
    m = FastLanguageModel.get_peft_model(m, r = 16, lora_alpha = 16, target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], random_state = 3407)
    rows = [f"Question: Who keeps the Veltrana lighthouse{x}? Answer: Orsolya Quibb keeps the Veltrana lighthouse." for x in ("", " at night", " in winter", " today")]
    tok.padding_side = "right"; short = tok(rows, return_tensors = "pt", padding = True).to("cuda"); g = torch.Generator().manual_seed(1)
    long = dict(input_ids = torch.randint(100, 20000, (2, 512), generator = g).cuda(), attention_mask = torch.ones(2, 512, dtype = torch.long).cuda())
    mid = dict(input_ids = torch.randint(100, 20000, (1, 200), generator = g).cuda(), attention_mask = torch.ones(1, 200, dtype = torch.long).cuda())
    m.train(); o = bnb.optim.AdamW8bit([p for p in m.parameters() if p.requires_grad], lr = 2e-4)
    for name, e in (("short", dict(short)), ("mid", mid), ("long", long), ("short_again", dict(short))):
        lab = e["input_ids"].masked_fill(e["attention_mask"] == 0, -100); L = []; T = []
        for s in range(50):
            sync(); t = time.perf_counter(); l = m(**e, labels = lab).loss; l.backward(); o.step(); o.zero_grad(); sync(); T.append(time.perf_counter() - t); L.append(l.item())
        T = sorted(T[10:]); R[name] = dict(rows = int(e["input_ids"].numel()), ms = 1e3 * T[len(T) // 2], p10 = 1e3 * T[4], p90 = 1e3 * T[-5], loss = [L[i] for i in (0, 1, 5, 10, 49)])
    R["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
elif kind == "kern":
    R["cells"] = []; dt = torch.bfloat16
    for N, K in ((1024, 1024), (3072, 1024), (1024, 3072), (2048, 1024), (4096, 4096)):
        g = torch.Generator().manual_seed(N + K); w = (torch.randn(N, K, generator = g) * 0.02).to(dt)
        l = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dt, quant_type = "nf4", compress_statistics = True); l.weight = bnb.nn.Params4bit(w, requires_grad = False, quant_type = "nf4", compress_statistics = True, module = l).cuda()
        qs = l.weight.quant_state; h = hashlib.sha256(l.weight.data.cpu().numpy().tobytes()).hexdigest()[:12]
        d16 = bnb.functional.dequantize_4bit(l.weight.data, qs); h16 = hashlib.sha256(d16.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12]
        import copy; q32 = copy.copy(qs); q32.dtype = torch.float32; d32 = bnb.functional.dequantize_4bit(l.weight.data, q32).float(); h32 = hashlib.sha256(d32.cpu().numpy().tobytes()).hexdigest()[:12]
        c = dict(N = N, K = K, packed = h, dec16 = h16, dec32 = h32, dequant_ms = None, rows = {})
        T = []
        for _ in range(60): sync(); t = time.perf_counter(); bnb.functional.dequantize_4bit(l.weight.data, qs); sync(); T.append(time.perf_counter() - t)
        c["dequant_ms"] = 1e3 * sorted(T)[30]
        for M in (1, 2, 8, 16, 29, 64, 100, 200, 256, 512, 1024, 2048):
            x = torch.randn(M, K, generator = g).to(dt).cuda(); ref = (x.double() @ d32.double().t()); refd = (x.double() @ d16.double().t())
            with torch.no_grad(): y = l(x)
            xg = x.clone().requires_grad_(); yg = l(xg); G = torch.randn(M, N, generator = g).to(dt).cuda(); yg.backward(G)
            def tm(f, n = 40):
                T = []
                for _ in range(n): sync(); t = time.perf_counter(); f(); sync(); T.append(time.perf_counter() - t)
                return 1e3 * sorted(T)[n // 2]
            def infer():
                with torch.no_grad(): l(x)
            def trn(): z = l(xg); z.backward(G)
            e = lambda a, b: float((a.double() - b).norm() / b.norm())
            c["rows"][M] = dict(infer_ms = tm(infer), train_ms = tm(trn), err_infer = e(y, ref), err_train = e(yg.detach(), ref), err_infer_dec16 = e(y, refd), sha = hashlib.sha256(y.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12], sha_train = hashlib.sha256(yg.detach().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12], sha_grad = hashlib.sha256(xg.grad.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:12])
        R["cells"].append(c)
elif kind == "logits":
    m, tok = load()
    if arm == "ref":  # the same 4-bit weights, every product and activation in float32
        for x in m.modules():
            if type(x).__name__ == "Linear4bit": x.compute_dtype = torch.float32; x.compute_type_is_set = True; x.weight.quant_state.dtype = torch.float32
        for p in list(m.parameters()) + list(m.buffers()):
            if p.is_floating_point() and type(p).__name__ != "Params4bit": p.data = p.data.float()
    base = "The quick brown fox jumps over the lazy dog. Water boils at 100 degrees at sea level, and light travels faster than sound. "
    ts = [base, base * 3, "Paris is the capital of France.", "def add(a, b):\n    return a + b\n", base * 12, "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."]
    res = []; m.eval()
    with torch.no_grad():
        for t in ts: res.append(m(tok(t, return_tensors = "pt").input_ids.cuda()).logits[0].float().cpu())
    R["n"] = [len(x) for x in res]; R["dtype"] = str(next(iter(m.parameters())).dtype); torch.save(res, out + ".pt")
json.dump(R, open(out, "w"), indent = 1); print("OK")
