"""Criteria: scripted chats, base versus head: tokens processed again that had been processed before."""
TITLE = "Prompt prefix kept between requests, base versus head"
MODE = "regression"
NEEDS = []
def gates(obs): return [(f"{s} finished every chat", len((obs.get(s) or {}).get("cells", {})) == (obs.get(s) or {}).get("asked"), str(list((obs.get(s) or {}).get("failed", {})))[:300]) for s in ("base", "head")]
def table(obs):
    b, h = ((obs.get(s) or {}).get("cells", {}) for s in ("base", "head")); K = ("prompts", "compactions", "breaks_at_compaction", "breaks_between", "system_or_tools_changed", "deep", "deep_again", "steps_between", "again", "work", "err", "sha")
    return "| chat | " + " | ".join(K) + " |\n|---|" + "---|" * len(K) + "\n" + "\n".join(f"| {c} | " + " | ".join(f"{b.get(c, {}).get('summary', {}).get(k)} / {h.get(c, {}).get('summary', {}).get(k)}" for k in K) + " |" for c in sorted({*b, *h}))
def head_is_worse(base, head):
    b, h = base["cells"], head["cells"]; bad = [c for c in h if c in b and h[c]["summary"]["work"] > 1.05 * b[c]["summary"]["work"]]
    return bool(bad), f"more tokens to process on head: {bad}"
