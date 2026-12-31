"""Step grids and text encoder files on the native engine: a measurement."""
TITLE = "native engine: Wan step grids, FLUX.2 klein text encoders"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; c = b.get("cells") or []
    return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-600:]), ("every group ended", not b.get("group_error"), str(b.get("group_error"))[-900:]), ("every cell has numbers", bool(c) and not any(x.get("error") for x in c), str([x.get("error") for x in c if x.get("error")])[:600])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = ["```"] + [x[:260] for x in b.get("sum", []) if not x.startswith("{")] + ["```", "", "| cell | s | LPIPS | worst | against more steps | motion | error |", "|---|---|---|---|---|---|---|"]
    return "\n".join(o + [f"| {c['name']} | {c.get('s')} | {c.get('lpips')} | {c.get('worst')} | {c.get('lpips_long')} | {c.get('motion')} | {str(c.get('error') or '')[:140].replace('|', '/')} |" for c in b.get("cells") or []])
