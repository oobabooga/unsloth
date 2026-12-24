"""Does the refactored code train the same as the version the 9 SFT seeds ran on?
  python equal.py run ARM bf16|4bit 0|1(dropout)   ARM: v1 (that version), v1b (again), split2 / split3 (v1, the LoRA weight gradients' GEMM cut into 2 / 3 pieces: same math, other kernel order), v2 (final code)
  python equal.py unit ARM                         LoRA_W alone in float32
  python equal.py judge
Rule, fixed by main before the run: float32 relative 1e-5 or better; bf16 not larger than the change from another kernel order (the larger of split2 and split3)."""
import json, math, os, sys
import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
def rel(a, b): return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def split(FL, parts):
    plain = FL._tokens_addmm_
    def cut(out, a, b, alpha):
        K = a.shape[1]; n = -(-K // parts); out.addmm_(a[:, :n], b[:n], alpha=alpha, beta=0)
        for i in range(n, K, n): out.addmm_(a[:, i : i + n], b[i : i + n], alpha=alpha, beta=1)
        return out
    assert plain is not None; FL._tokens_addmm_ = cut


def unit(arm):
    import unsloth  # noqa: F401
    from unsloth.kernels import fast_lora as FL
    res = {}
    for p in (None, 0.05):
        for bias in (False, True):
            g = torch.Generator(DEV).manual_seed(0); r = lambda *s: torch.randn(*s, device=DEV, generator=g)
            X, W, A, B, dY = r(2, 512, 640).requires_grad_(), r(768, 640) * .03, r(16, 640).requires_grad_(), (r(768, 16) * .01).requires_grad_(), r(2, 512, 768); b = (r(768) * .01).requires_grad_() if bias else None
            torch.manual_seed(1); Y = FL._apply(FL.LoRA_W, X, W, None, A, B, 0.5, p, b, *((False, True) if arm == "v2" else ())) if (p or bias) else FL._apply(FL.LoRA_W, X, W, None, A, B, 0.5); Y.backward(dY)
            res[f"dropout {p} bias {bias}"] = [t.detach().cpu() for t in (Y, X.grad, A.grad, B.grad, *([b.grad] if bias else []))]
    torch.save(res, f"unit_{arm}.pt"); print("UNIT", arm, DEV, os.path.dirname(unsloth.__file__), flush=True)


def run(arm, bits, drop):
    os.environ["TINY"] = os.environ.get("TINY", ""); sys.argv = ["lora_first.py", "none"]
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_first.py")).read().split('a = sys.argv\n')[0]; k = {"__name__": "kit"}; exec(compile(src, "lora_first.py", "exec"), k)
    FL = k["FL"]; new = hasattr(FL, "_lora_XA"); assert new == (arm == "v2"), (arm, "wrong tree"); arm.startswith("split") and split(FL, int(arm[5:]))
    model, tok = k["build"](bits, 0, 0.05 if drop else 0.0); coll = k["UnslothVisionDataCollator"](model, tok); data = k["rows"]("train[:12]"); marked = k["switch"](model, True)
    bs = [k["move"](coll(data[i : i + 4])) for i in (0, 4, 8)]; P = {n: p for n, p in model.named_parameters() if p.requires_grad}; g = torch.Generator().manual_seed(5)
    def step(b, seed):
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.autocast(DEV, torch.bfloat16): loss = model(**b).loss
        loss.backward(); return loss.item()
    # The gradients at a fixed small LoRA (B is 0 at the start, which would give A no gradient).
    with torch.no_grad():
        for n, p in P.items():
            if "lora_B" in n: p.copy_(torch.randn(p.shape, generator=g).to(p) * 1e-3)
    # Warm first: the switch to compiled blocks is timed, and compiled blocks draw their dropout in another order (seen 12-24: the same code gave two results).
    for i in range(12): step(bs[i % 3], 50 + i)
    for p in P.values(): p.grad = None
    l0 = step(bs[0], 7); grads = {n: p.grad.detach().float().cpu() for n, p in P.items()}
    for n, p in P.items():
        p.grad = None
        if "lora_B" in n: p.data.zero_()
    opt = torch.optim.AdamW(P.values(), lr=2e-4); losses = []; FL.LORA_FIRST_PEFT_STATS.clear()
    for i in range(30): losses.append(step(bs[i % 3], 100 + i)); opt.step(); opt.zero_grad(set_to_none=True)
    torch.save(dict(l0=l0, grads=grads, losses=losses), f"eq_{bits}_{drop}_{arm}.pt"); print("EQ", json.dumps(dict(arm=arm, bits=bits, dropout=drop, marked=marked, calls=dict(FL.LORA_FIRST_PEFT_STATS), l0=l0, first=losses[0], last=losses[-1])), flush=True)
    sys.stderr.flush(); os._exit(0)  # one run aborted while the process shut down (std::bad_alloc after the result was saved, 12-24)


def judge():
    ok = True; only = a[2:4]
    u, w = torch.load("unit_v1.pt"), torch.load("unit_v2.pt")
    for c in u: r = max(rel(y, x) for x, y in zip(u[c], w[c])); ok &= r <= 1e-5; print("UNIT32", c, "largest relative change %.2e" % r)
    for bits in ("bf16", "4bit"):
        for drop in (0, 1):
            if only and only != [bits, str(drop)]: continue
            R = {x: torch.load(f"eq_{bits}_{drop}_{x}.pt") for x in ("v1", "v1b", "split2", "split3", "v2")}; o = R["v1"]; m = {}
            for x in ("v1b", "split2", "split3", "v2"):
                n = R[x]; num = {s: math.sqrt(sum((n["grads"][k].double() - o["grads"][k].double()).square().sum().item() for k in o["grads"] if s in k) / sum(o["grads"][k].double().square().sum().item() for k in o["grads"] if s in k)) for s in ("lora_A", "lora_B")}
                m[x] = dict(grad_A=num["lora_A"], grad_B=num["lora_B"], loss_rms=math.sqrt(sum((p - q) ** 2 for p, q in zip(n["losses"], o["losses"])) / 30), loss_max=max(abs(p - q) for p, q in zip(n["losses"], o["losses"])))
                print("EQ_DIFF", bits, "dropout" if drop else "no dropout", x, " ".join(f"{k} {v:.2e}" for k, v in m[x].items()), flush=True)
            good = {k: m["v2"][k] <= max(m["split2"][k], m["split3"][k]) for k in m["v2"]}; ok &= all(good.values()); print("EQ_RULE", bits, "dropout" if drop else "no dropout", good)
    print("EQ_VERDICT", *only, "PASS" if ok else "LARGER")


a = sys.argv
if a[1] == "unit": unit(a[2])
elif a[1] == "run": run(a[2], a[3], int(a[4]))
else: judge()
