"""python g3.py MODEL MODE [late] : Gemma 3 as users call it: is every answer with decode graphs the one without them, in all the ways the cache is used again. late: with UNSLOTH_DECODE_GENERIC_GRAPHS_KEEP=0, set after the import."""
import os, sys, time
def main():
    MODEL, MODE = sys.argv[1:3]
    import torch
    if not torch.cuda.is_available(): print("NO CARD"); sys.exit(0 if os.environ.get("FND_CPU") or os.environ.get("TESTQ_REHEARSAL") else 7)
    import unsloth, unsloth_zoo, transformers; from unsloth import FastLanguageModel as F, FastModel
    from unsloth.models import _decode_graphs as D, _generic_decode_graphs as G
    if "late" in sys.argv: os.environ["UNSLOTH_DECODE_GENERIC_GRAPHS_KEEP"] = "0"
    tag = os.path.basename(MODEL)[:20] + " " + MODE + (" KEEP=0" if "late" in sys.argv else ""); bad = []
    def p(*a): print("ARM G3", tag, *a, flush = True)
    import inspect; from unsloth_zoo.temporary_patches import misc
    p("transformers", transformers.__version__, torch.cuda.get_device_name(0), "| mask fix in the tree", "q_offset.clone()" in inspect.getsource(misc))
    k = dict(max_seq_length = 4096, load_in_4bit = MODE == "4bit", **(dict(use_exact_model_name = True) if MODE == "4bit" else {})); k.update({"auto": {}, "bf16": dict(dtype = torch.bfloat16), "4bit": {}, "fp8": dict(load_in_fp8 = True)}[MODE])
    m, t = FastModel.from_pretrained(MODEL, **k); F.for_inference(m); tok = getattr(t, "tokenizer", t); tok.padding_side = "left"; tok.pad_token = tok.pad_token or tok.eos_token
    c = m.config.get_text_config(); p("window", c.sliding_window, "heads", c.num_attention_heads, "layers", c.num_hidden_layers)
    # A story with a fact at the start and a question at the end; every prompt is another text.
    def text(words, seed): import random; r = random.Random(seed); names = ["Anna", "Ben", "Clara", "David", "Emma", "Felix"]; things = ["lamp", "boat", "clock", "violin", "kite", "ladder"]; places = ["harbour", "library", "market", "station", "garden", "tower"]; return f"The secret word of this story is {r.choice(things)}{r.randint(100, 999)}. " + " ".join(f"{r.choice(names)} took the {r.choice(things)} to the {r.choice(places)} on day {i}." for i in range(words // 10)) + " Summarize the story and say the secret word:"
    from transformers import LogitsProcessor
    class Keep(LogitsProcessor):
        def __init__(self): self.rows = []
        def __call__(self, ids, scores): self.rows.append(scores.detach().float().cpu()); return scores
    def gen(texts, on, n = 40):
        os.environ.pop("UNSLOTH_DECODE_CUDA_GRAPHS", None)
        if not on: os.environ["UNSLOTH_DECODE_CUDA_GRAPHS"] = "0"
        e = {a: b.cuda() for a, b in tok(texts, return_tensors = "pt", padding = True).items() if a in ("input_ids", "attention_mask")}; kp = Keep(); torch.cuda.synchronize(); a = time.perf_counter()
        r = m.generate(**e, max_new_tokens = n, do_sample = False, eos_token_id = -1, pad_token_id = tok.pad_token_id, logits_processor = [kp]); torch.cuda.synchronize(); return r[:, e["input_ids"].shape[1] :].cpu(), torch.stack(kp.rows, 1), e["input_ids"].shape[1], time.perf_counter() - a
    calls = []  # the calls with graphs run one after another, as a user's do: a call without them would drop the kept cache
    def check(name, texts, order):
        r0 = G.PLANS.get("reused kept cache", 0); s0 = G.stats(m).get("replays", 0); got = gen(texts, True); calls.append((name, texts, got, G.PLANS.get("reused kept cache", 0) - r0, G.stats(m).get("replays", 0) - s0))
    def judge(name, texts, got, used, replays):
        want = gen(texts, False); worst = first = 0; other = 0; words = 0
        for i in range(len(texts)):
            d = (want[0][i] != got[0][i]).nonzero(); u = (int(d[0]) if len(d) else len(want[0][i]) - 1) + 1; other += bool(len(d)); words += int((want[0][i] != got[0][i]).sum()); x = want[1][i, :u].log_softmax(-1); kl = (x.exp() * (x - got[1][i, :u].log_softmax(-1))).sum(-1); worst = max(worst, kl.max().item()); first = max(first, kl[0].item())
        ok = worst < 0.02; ok or bad.append(name)
        p("ok   " if ok else "WRONG", f"{name:44s} prompt {want[2]:5d} x {len(texts)} (x heads = {want[2] * len(texts) * c.num_attention_heads}) | other words in {other} of {len(texts)} rows, {100 * words / want[0].numel():.0f} % of the words, KL first word {first:.4f} max {worst:.4f} | cache used again {used}, replays {replays} | {want[3]:.2f} s -> {got[3]:.2f} s")
    L = [text(1300, 1), text(1300, 2), text(1000, 3)]
    for i, n in enumerate(("first call", "second call, another text", "third call, a shorter prompt")): check("one long prompt: " + n, [L[i]], i)
    for i in (1, 2): check(f"one short prompt, call {i}", [text(60, i)], i)
    for i in (1, 2, 3): check(f"8 prompts of one size class, padded, call {i}", [text(170 + 10 * j, 10 * i + j) for j in range(8)], i)
    chat = text(700, 7)
    for i in (1, 2, 3): check(f"chat, turn {i}", [chat], i); chat += " Fine. And what did they do on the next day? " + text(150, 70 + i)
    for x in calls: judge(*x)
    p("calls that used the cache again", sum(x[3] for x in calls), "of", len(calls)); p("RESULT", "all right" if not bad else f"{len(bad)} WRONG: {bad}")
    sys.exit(0 if not bad or "expect" in sys.argv else 1)
if __name__ == "__main__": main()
