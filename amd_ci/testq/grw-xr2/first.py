# first.py NAME [fp32] : granite-3.1-1b-a400m-base, LoRA on experts and attention. (1) loss after ONE first update at several rates, every arm with the same update (made by the first arm);
# (2) a short training per seed and the held-out loss in the arm's own precision; first.py eval : the held-out loss of every adapter with one float32 forward
import glob, json, lzma, os, random, sys, time
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("TESTQ_OUT", ".")
import unsloth, unsloth_zoo, torch
from unsloth import FastLanguageModel as F
MODEL = "ibm-granite/granite-3.1-1b-a400m-base"; L, BS, STEPS, LR = 256, 4, int(os.environ.get("STEPS", 30)), float(os.environ.get("LR", 5e-5)); SEEDS = [int(v) for v in os.environ.get("SEEDS", "0,1,2").split(",")]
name = sys.argv[1]; fp = "fp32" in sys.argv or name == "eval"; card = torch.cuda.is_available(); dev = "cuda" if card else "cpu"
m, tok = F.from_pretrained(MODEL, max_seq_length = L, load_in_4bit = False, dtype = torch.float32 if fp else torch.bfloat16)
m = F.get_peft_model(m, r = 16, lora_alpha = 16, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj"], use_gradient_checkpointing = False, random_state = 3407)
rows = [tok(json.loads(x), add_special_tokens = False)["input_ids"][:L] for x in lzma.open(H + "/rows.jsonl.xz").read().decode().split("\n") if x]
rows = [r for r in rows if len(r) == L]; held, train = rows[:48], rows[48:]
for x in m.modules():   # this model asks for 10% attention dropout: noise 100 times larger than the update
    if getattr(x, "attention_dropout", 0): x.attention_dropout = 0.0
    if getattr(getattr(x, "config", None), "attention_dropout", 0): x.config.attention_dropout = 0.0
P = {n: p for n, p in m.named_parameters() if p.requires_grad}; P0 = {n: p.detach().clone() for n, p in P.items()}
print("SETUP", sys.argv[1:], unsloth.__file__, unsloth_zoo.__file__, "experts LoRA", sum("experts" in n for n in P), "of", len(P), {str(p.dtype) for n, p in m.named_parameters() if "experts" in n and "lora" not in n}, "rows", len(train), flush = True)
C = {"addend": 0, "plain": 0}
try:
    import unsloth.kernels.moe.grouped_gemm.interface as gg; _f = gg.grouped_gemm_forward
    def counted(*a, **k): C["addend" if k.get("addend") is not None else "plain"] += 1; return _f(*a, **k)
    gg.grouped_gemm_forward = counted
except Exception as ex: print("no counter", ex)
ac = lambda: torch.autocast(dev, dtype = torch.bfloat16, enabled = not fp); xs = lambda r: torch.tensor(r).to(dev)
def loss(x):
    with ac(): return m(input_ids = x, attention_mask = torch.ones_like(x), labels = x, use_cache = False).loss
def score():
    m.eval()
    with torch.no_grad(): v = sum(float(loss(xs(held[i:i + 4]))) for i in range(0, len(held), 4)) / (len(held) // 4)
    F.for_training(m); return v
def put(w):
    with torch.no_grad(): [P[n].copy_(w[n]) for n in P]
if name == "eval":
    print("HELD32 untouched", round(score(), 5), flush = True)
    for f in sorted(glob.glob(OUT + "/*.pt")):
        if "update" in f: continue
        put(torch.load(f, map_location = dev)); print("HELD32", os.path.basename(f)[:-3], round(score(), 5), flush = True)
    os._exit(0)
F.for_training(m); x = xs(train[:BS]); l = loss(x); l.backward(); u = f"{OUT}/update.pt"
if not os.path.exists(u): torch.save({n: (p.grad.float() / (p.grad.float().abs() + 1e-8)).cpu() for n, p in P.items()}, u)
U = {n: t.to(dev) for n, t in torch.load(u).items()}; G = {n: p.grad.float() for n, p in P.items()}; zero = float(l.detach()); m.zero_grad(set_to_none = True); C0 = dict(C)
for part in ("experts", "all"):
    want = sum(float((G[n] * U[n]).sum()) for n in P if part == "all" or "experts" in n); got = {}
    for lr in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 2e-4):
        with torch.no_grad(): [P[n].copy_(P0[n] - lr * U[n]) if part == "all" or "experts" in n else P[n].copy_(P0[n]) for n in P]; got[lr] = [round(zero - float(loss(x).detach()), 6), round(want * lr, 6)]
    print("FIRST", name, part, json.dumps(got), flush = True)
print("AGAIN", name, round(zero, 6), [(put(P0), round(float(loss(xs(train[:BS]))), 6))[1] for _ in range(2)], flush = True)
print("COUNT", json.dumps(C0), flush = True); own = {}
for seed in SEEDS:
    put(P0); o = torch.optim.AdamW(P.values(), lr = LR, weight_decay = 0.0); order = list(range(len(train))); random.Random(seed).shuffle(order); got, S = [], []
    for i in range(STEPS):
        x = xs([train[order[(BS * i + j) % len(order)]] for j in range(BS)]); s = time.perf_counter(); l = loss(x); l.backward(); o.step(); o.zero_grad(set_to_none = True); got.append(float(l)); S.append(time.perf_counter() - s)
    torch.save({n: p.detach().float().cpu() for n, p in P.items()}, f"{OUT}/{name}_s{seed}.pt")
    print("RUN", name, seed, json.dumps(dict(loss = [round(v, 4) for v in got[::5]] + [round(got[-1], 5)], held_own = round(score(), 5), s = round(sorted(S)[len(S) // 2], 3), peak = torch.cuda.max_memory_allocated() >> 20 if card else 0)), flush = True)
os._exit(0)
