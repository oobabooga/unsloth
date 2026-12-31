"""A white logo in an edit: the picture sent before and the one sent now, same seeds, results attached for a look."""
TITLE = "FLUX.2 klein 4B edits with a white logo, gfx1151 (PyTorch ROCm)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; q = h.get("pics") or {}; bad = [f"{k}: {v['error']}"[:300] for k, v in q.items() if v.get("error")]; dark = {v.get("pixels") for k, v in q.items() if k.startswith("ref_dark")}
    return [("ran to the end", bool(h.get("done")) and not h.get("error"), str(h.get("error"))), ("every picture was made", len(q) > 10 and not bad, str(bad)[:900]), ("a dark logo gives the same picture twice", len(dark) == 1, str(dark))]
def head_is_worse(base, head):
    q = head.get("pics") or {}; same = [k for k, v in q.items() if k.startswith("ref_star_before") and v.get("pixels") == (q.get(k.replace("before", "after")) or {}).get("pixels")]
    return bool(same), f"same picture before and after: {same}" if same else "the logo changes the result"
def table(obs):
    q = (obs.get("head") or {}).get("pics") or {}; return "\n".join(["| picture | s | pixels |", "|---|---|---|"] + [f"| {k} | {v.get('s')} | {v.get('pixels')} | {str(v.get('error') or '')[:120]}" for k, v in q.items()])
