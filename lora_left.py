"""How much of a small LoRA survives when it is added to one real layer's output, through Unsloth's own training forward and backward.
Layer 14 of Qwen3-1.7B with real activations; the same LoRA (rank 16) in every arm, sized 1% / 0.1% / 0.02% of the weight. Every arm is its own process.
Every row names the route that really ran: which fused Function or PEFT module, and whether base and LoRA were rounded once (lora_first) or the LoRA was added to a rounded base.
OUT  = <y(with LoRA) - y(LoRA at 0), d> / <d, d>, d = the exact LoRA output. DX = the same for the LoRA's part of the input gradient. GRAD = <g, exact g> / <exact g, exact g> for lora_A and lora_B."""
import json, os, subprocess, sys, time
TINY = os.environ.get("TINY"); MODEL, L = "Qwen/Qwen3-0.6B" if TINY else "Qwen/Qwen3-1.7B", 14; N, SEQ = (2, 64) if TINY else (4, 1024); SIZES = (0.01, 0.001, 0.0002)
Q, V = "unsloth/Qwen3-0.6B" if TINY else "unsloth/Qwen3-1.7B", "unsloth/Qwen3-VL-2B-Instruct"; B4, B16 = dict(load_in_4bit=True, dtype="bfloat16"), dict(load_in_4bit=False, dtype="bfloat16"); GEN = {"UNSLOTH_USE_NEW_MODEL": "1"}; DROP = dict(lora_dropout=0.05)
C = {  # arm: (repo, load kwargs, peft kwargs, env)
 "4bit_vision": (V, B4, {}, {}), "bf16_vision": (V, B16, {}, {}),                      # a real vision model through FastVisionModel
 "4bit": (Q, B4, {}, {}), "4bit_dropout": (Q, B4, DROP, {}), "bf16": (Q, B16, {}, {}), "bf16_dropout": (Q, B16, DROP, {}),
 "4bit_vision_dropout": (V, B4, DROP, {}), "bf16_vision_dropout": (V, B16, DROP, {}),
 "4bit_general": (Q, B4, {}, GEN), "bf16_general": (Q, B16, {}, GEN),                  # a text model through the general class
 "4bit_int8base": (Q, B4, {}, {"UNSLOTH_LORA_BASE_INT8": "1"}), "4bit_lorabias": (Q, B4, dict(lora_bias=True), {}), "bf16_lorabias": (Q, B16, dict(lora_bias=True), {}),
 "4bit_fp16": (Q, dict(load_in_4bit=True, dtype="float16"), {}, {}), "fp16": (Q, dict(load_in_4bit=False, dtype="float16"), {}, {}),
 "4bit_grpo_vllm_order": (Q, B4, {}, {"UNSLOTH_LORA_FUSED_PASSES": "0"}),              # reported only
}
def out(tag, **k): print(tag, json.dumps(k), flush=True)


def acts():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t = AutoTokenizer.from_pretrained(MODEL); m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu").eval(); q = load_dataset("openai/gsm8k", "main", split="train[:400]")
    ids = t("\n\n".join(a + "\n" + b for a, b in zip(q["question"], q["answer"])), return_tensors="pt").input_ids[0][: N * SEQ].view(N, SEQ).to(m.device); S = {}; l = m.model.layers[L]; P = {"q": l.self_attn.q_proj, "k": l.self_attn.k_proj, "v": l.self_attn.v_proj, "o": l.self_attn.o_proj, "gate": l.mlp.gate_proj, "up": l.mlp.up_proj, "down": l.mlp.down_proj}
    for n in ("q", "o", "gate"): P[n].register_forward_pre_hook(lambda _, a, n=n: S.__setitem__(n, a[0].detach().float().cpu()))
    with torch.no_grad(): m(input_ids=ids)
    torch.save({"x": S, "w": {n: p.weight.detach().float().cpu() for n, p in P.items()}}, "acts.pt"); out("ACTS", rows=N * SEQ, hidden=S["q"].shape[-1])


def one(arm):
    repo, load, peft_kw, _ = C[arm]
    from unsloth import FastLanguageModel, FastModel, FastVisionModel
    import torch, torch.nn.functional as F
    dt = getattr(torch, load["dtype"]); load = {**load, "dtype": dt}; dev = "cuda" if torch.cuda.is_available() else "cpu"; assert dev == "cuda" or TINY, "no GPU"
    api = FastVisionModel if repo == V else FastModel if "general" in arm else FastLanguageModel
    model, _ = api.from_pretrained(repo, max_seq_length=2048, **load)
    T = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    model = api.get_peft_model(model, r=16, lora_alpha=16, target_modules=T, use_gradient_checkpointing=False, **{"lora_dropout": 0, "bias": "none", **peft_kw}); api.for_training(model); model.train()
    layer = next(m for n, m in model.named_modules() if n.endswith(f"layers.{L}") and hasattr(m, "self_attn") and "visual" not in n); at, mlp = layer.self_attn, layer.mlp; P = {"q": at.q_proj, "k": at.k_proj, "v": at.v_proj, "o": at.o_proj, "gate": mlp.gate_proj, "up": mlp.up_proj, "down": mlp.down_proj}
    Z = torch.load("acts.pt"); X = {n: v.to(dev, dt) for n, v in Z["x"].items()}; W = {n: v.to(dev) for n, v in Z["w"].items()}
    for n, p in P.items():  # the base weight this arm really uses, where it can be read
        w = getattr(p, "base_layer", p).weight; qs = getattr(w, "quant_state", None)
        if qs is not None and type(w).__name__ == "Params4bit":
            import bitsandbytes.functional as BF; W[n] = BF.dequantize_4bit(w.data, qs).float()
        elif w.dtype in (torch.bfloat16, torch.float16, torch.float32) and w.shape == W[n].shape and type(w.data) is torch.Tensor: W[n] = w.data.float()
    G = torch.Generator(dev).manual_seed(0); ab = {}
    for n, w in W.items(): a, b = torch.randn(16, w.shape[1], device=dev, generator=G), torch.randn(w.shape[0], 16, device=dev, generator=G); ab[n] = (a / a.norm(dim=1, keepdim=True), b * (w.norm() / (b @ (a / a.norm(dim=1, keepdim=True))).norm()))
    def put(size):
        for n, p in P.items(): p.lora_A["default"].weight.data.copy_(ab[n][0]); p.lora_B["default"].weight.data.copy_(ab[n][1] * size)
        for p in P.values():
            if getattr(p.lora_B["default"], "bias", None) is not None: p.lora_B["default"].bias.data.zero_()
            for q in (p.lora_A["default"].weight, p.lora_B["default"].weight): q.grad = None; q.__dict__.pop("_fast_lora", None)
    qkv = getattr(at, "apply_qkv", None); ao = getattr(at, "apply_o", None); name = lambda f: getattr(f, "__name__", str(f)) if f is not None else "projection modules"
    f_qkv = (lambda x: qkv(at, x)) if qkv is not None else (lambda x: (at.q_proj(x), at.k_proj(x), at.v_proj(x))); f_o = (lambda x: (ao(at, x),)) if ao is not None else (lambda x: (at.o_proj(x),)); base = getattr(at.q_proj, "base_layer", at.q_proj)
    from unsloth.kernels.utils import get_lora_parameters; from unsloth.kernels import utils as U
    w0, wq = get_lora_parameters(at.q_proj)[:2]
    try: ok = bool(U._lora_fused_ok(w0, wq, dt))
    except Exception as e: ok = repr(e)[:80]
    from unsloth.kernels import fast_lora as FL; SEEN = []; f_apply, f_mm = FL._apply, FL.matmul_lora
    def _apply(fn, *a): SEEN.append(fn.__name__); return f_apply(fn, *a)
    def _mm(X_, W_, Wq_, A_, *a, **k): SEEN.append("base alone, LoRA after" if A_ is None else "rounded once" if k.get("fused", True) and U._lora_fused_ok(W_, Wq_, X_.dtype) else "LoRA after"); return f_mm(X_, W_, Wq_, A_, *a, **k)
    FL._apply, FL.matmul_lora = _apply, _mm; [p.register_forward_hook(lambda m, *_: SEEN.append("PEFT " + type(m).__module__.split(".")[-1] + "." + type(m).__name__)) for p in P.values()]
    def route():
        o = sorted(set(SEEN)); SEEN.clear(); return ", ".join(o) or "nothing seen"
    out("ROUTE", arm=arm, qkv=name(qkv), o=name(ao), base=type(base).__name__, weight=f"{type(w0).__name__} {w0.dtype}", state=type(wq).__name__, one_rounding_rule=ok, lora_dtype=str(at.q_proj.lora_A["default"].weight.dtype))
    share = lambda y, d: round(((y.double() * d.double()).sum() / (d.double() ** 2).sum()).item(), 4)
    D = {n: torch.randn(N, SEQ, w.shape[0], device=dev, generator=G).to(dt) for n, w in W.items()}
    def run(f, xn, names, seed=0):
        leaf = X[xn].clone().requires_grad_(True); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.autocast(dev, dt): ys = f(leaf * 1)
        keep = [y.detach().float() for y in ys]; torch.autograd.backward([y for y in ys], [D[n].to(y.dtype) for n, y in zip(names, ys)]); return keep, leaf.grad.float(), {n: (P[n].lora_A["default"].weight.grad, P[n].lora_B["default"].weight.grad) for n in names}
    for f, xn, names in ((f_qkv, "q", "qkv"), (f_o, "o", "o")):
        put(0.0); y0, g0, _ = run(f, xn, names); x = X[xn].float(); route()
        for size in SIZES:
            put(size); y1, g1, grads = run(f, xn, names); dx = 0; how = route()
            for i, n in enumerate(names):
                a, b = ab[n][0], ab[n][1] * size; d = (x @ a.T) @ b.T; dy = D[n].float(); dx = dx + (dy @ b) @ a; ga, gb = grads[n]; ea = (dy @ b).flatten(0, 1).T @ x.flatten(0, 1); eb = dy.flatten(0, 1).T @ (x @ a.T).flatten(0, 1)
                out("ROW", arm=arm, proj=n, size_pct=size * 100, out_kept=share(y1[i] - y0[i], d), lora_over_output_pct=round(100 * (d.norm() / y0[i].norm()).item(), 4), grad_A=share(ga, ea), grad_B=share(gb, eb), route=how)
            out("DX", arm=arm, proj=names, size_pct=size * 100, dx_kept=share(g1 - g0, dx))
    # the MLP as a whole (LoRA_MLP), against the same function in float32 on the released weights
    act = F.silu; x = X["gate"].float(); lin = lambda x, n, s: x @ W[n].T + (x @ ab[n][0].T) @ (ab[n][1] * s).T; exact = lambda s: lin(act(lin(x, "gate", s)) * lin(x, "up", s), "down", s); put(0.0); torch.manual_seed(0)
    with torch.autocast(dev, dt), torch.no_grad(): m0 = mlp(X["gate"].clone()).float()
    for size in SIZES:
        put(size); torch.manual_seed(0); route()
        with torch.autocast(dev, dt): m1 = mlp(X["gate"].clone().requires_grad_(True) * 1).detach().float()
        out("ROW", arm=arm, proj="mlp", size_pct=size * 100, out_kept=share(m1 - m0, exact(size) - exact(0.0)), route=route())
    try:  # generation: one token at a time
        from unsloth.kernels.utils import fast_linear_forward; rows = X["q"].flatten(0, 1)[:256]
        with torch.no_grad():
            put(0.0); g0 = torch.cat([fast_linear_forward(at.q_proj, r[None, None]).float() for r in rows], 1)
            for size in SIZES: put(size); route(); g1 = torch.cat([fast_linear_forward(at.q_proj, r[None, None]).float() for r in rows], 1); out("GEN", arm=arm, size_pct=size * 100, out_kept=share(g1 - g0, ((rows.float() @ ab["q"][0].T) @ (ab["q"][1] * size).T)[None]), route="fast_linear_forward, " + route())
    except Exception as e: out("GEN_ERROR", arm=arm, error=repr(e)[:200])
    out("STATS", arm=arm, first=os.environ.get("UNSLOTH_LORA_FIRST_PEFT", "1"), stats=dict(getattr(FL, "LORA_FIRST_PEFT_STATS", {})), marked=sum("_unsloth_fused_lora_forward" in m.__dict__ for m in model.modules()))
    out("ARM_OK", arm=arm, card=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", torch=torch.__version__)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "acts": acts()
    elif len(sys.argv) > 1 and sys.argv[1] in C: one(sys.argv[1])
    else:
        lines = []; bad = []
        for a in ["acts", *(sys.argv[1].split(",") if len(sys.argv) > 1 else C)]:
            r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), a], env={**os.environ, **(C[a][3] if a in C else {})}, capture_output=True, text=True, timeout=1500); keep = [l for l in r.stdout.splitlines() if l.split(" ")[0] in ("ACTS", "ROUTE", "ROW", "DX", "GEN", "GEN_ERROR", "STATS", "ARM_OK")]; print("\n".join(keep), flush=True); lines += keep
            if r.returncode: bad.append(a); print("ARM_FAILED", a, "\n".join((r.stdout + r.stderr).splitlines()[-14:]), flush=True)
        J = [(l.split(" ", 1)[0], json.loads(l.split(" ", 1)[1])) for l in lines]; mean = lambda v: round(sum(v) / len(v), 3) if v else None
        print("TABLE share of the LoRA left at 1% / 0.1% / 0.02% of the weight"); print("| arm | route (q k v) | route (mlp) | q k v | o | mlp | input gradient | one token | grad A | grad B |")
        for a in C:
            g = lambda tag, key, projs=None: " / ".join(str(mean([r[key] for t, r in J if t == tag and r["arm"] == a and r["size_pct"] == s * 100 and (projs is None or r["proj"] in projs)])) for s in SIZES)
            way = lambda *p: " ; ".join(sorted({r["route"] for t, r in J if t == "ROW" and r["arm"] == a and r["proj"] in p})) or "none"
            print("|", a, "|", " | ".join((way(*"qkv"), way("mlp"), g("ROW", "out_kept", "qkv"), g("ROW", "out_kept", "o"), g("ROW", "out_kept", ("mlp",)), g("DX", "dx_kept"), g("GEN", "out_kept"), g("ROW", "grad_A", "qkvo"), g("ROW", "grad_B", "qkvo"))), "|")
        open("rows.txt", "w").write("\n".join(lines)); print("ALL_DONE failed:", bad); sys.exit(1 if len(bad) > len(C) // 2 else 0)
