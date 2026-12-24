"""Criteria: the CPU embedder is faster and its vectors are the same."""
import statistics as st
TITLE = "Speed and vectors of the CPU embedder"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s} finished", o.get("rc") == 0, str(o.get("setup"))[:700]))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), ""))
    return out
def _far(b, h):
    return max(abs(x - y) for n in b["vectors"] for u, v in zip(b["vectors"][n], h["vectors"][n]) for x, y in zip(u, v))
def table(obs):
    b, h = obs["base"]["runs"], obs["head"]["runs"]; lines = ["| texts | base, run 1 | base, run 2 | head, run 1 | head, run 2 |", "|---|---|---|---|---|"]
    f = lambda r, n: f"{st.median(r['runs'][n]):.1f} ({min(r['runs'][n]):.1f} to {max(r['runs'][n]):.1f})"
    for n in b[0]["runs"]: lines.append(f"| {n}, texts per second | " + " | ".join(f(r, n) for r in (*b, *h)) + " |")
    lines += ["", f"Layers in oneDNN: base {b[0]['routed']} of {b[0]['linears']}, head {h[0]['routed']} of {h[0]['linears']}. Model {h[0]['model']} on {h[0]['device']}.", f"Largest difference between two numbers of a vector: base against itself {_far(b[0], b[1]):.2e}, base against head {_far(b[0], h[0]):.2e}."]
    return "\n".join(lines)
def head_is_worse(base, head):
    m = lambda o, n: st.median([x for r in o["runs"] for x in r["runs"][n]])
    slow = [n for n in base["runs"][0]["runs"] if m(head, n) < 0.95 * m(base, n)]
    return bool(slow) or _far(base["runs"][0], head["runs"][0]) > 1e-5, f"slower: {slow}"
