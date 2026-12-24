"""Criteria: recorded runs replayed without a model: every prompt of head is the same text as on base."""
TITLE = "Recorded runs replayed, prompts of base versus head"
MODE = "regression"
NEEDS = []


def gates(obs):
    out = []
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows") or []
        bad = [r for r in rows if r["rc"]]
        out.append((f"{s} replayed every run", not bad, f"{len(rows)} runs, failed {bad[:3]}"))
    return out


def _held(o):
    return sum(v[-1][1].count("1") for v in o["vis"].values() if v)


def table(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    if not b or not h:
        return "one side is missing"
    names = set(b["sha"]) | set(h["sha"])
    other = sorted(n for n in names if b["sha"].get(n) != h["sha"].get(n))
    told = "\n\n".join(f"{s} {k}\n```\n{v if isinstance(v, str) else chr(10).join(str(x)[:1500] for x in v)}\n```" for s, o in (("base", b), ("head", h)) for k, v in (o.get("said") or {}).items())
    return told[:60000] + f"\n\n{len(names)} prompts, {len(other)} differ: {other[:40]}\n\nfacts in the last prompt: {_held(b)} -> {_held(h)}"


def head_is_worse(base, head):
    return _held(head) < _held(base), f"facts in the last prompt {_held(base)} -> {_held(head)}"
