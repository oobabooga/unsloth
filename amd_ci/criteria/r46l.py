"""After Automatic ran from the INT8 file, Speed Eager must be answered with a question; the loaded model stays and draws the next picture."""
TITLE = "Z-Image-Turbo on gfx1151: Automatic, then Speed Eager with only the INT8 file here"
MODE = "differential"
NEEDS = ["gpu", "rocm"]
def _l(o, n): return ((o or {}).get("loads") or {}).get(n) or {}
def _p(o, n): return ((o or {}).get("pictures") or {}).get(n) or {}
def gates(obs):
    q = [obs.get("base") or {}, obs.get("head") or {}]
    return [("no error", not any(o.get("error") for o in q), str([o.get("error") for o in q])[:600]), ("Automatic runs from the INT8 file alone", all(_l(o, "automatic").get("loaded") and _l(o, "automatic").get("artifact") and not _l(o, "automatic").get("full") and _p(o, "automatic").get("sha") for o in q), str([_l(o, "automatic") for o in q])[:900]),
            ("Speed Off already asks in both", all(_l(o, "off").get("answer", "").startswith("HTTP 409") and _p(o, "after_off").get("sha") for o in q), str([_l(o, "off") for o in q])[:700])]
def base_shows_defect(base):
    e = _l(base, "eager"); return e.get("answer") == "HTTP 200" and not e.get("loaded") and not _p(base, "after_eager").get("sha"), str(e)[:500]
def head_is_fixed(head):
    e = _l(head, "eager"); ok = e.get("answer", "").startswith("HTTP 409") and " GB of files" in e["answer"] and e.get("loaded") and e.get("quant") == _l(head, "automatic").get("quant") and _p(head, "after_eager").get("sha")
    return bool(ok), str(e)[:500]
def table(obs):
    k = ("answer", "answer_s", "then", "loaded", "quant", "artifact", "full", "s"); rows = ["| state | load | " + " | ".join(k) + " | next picture |", "|---" * (len(k) + 3) + "|"]
    for s in ("base", "head"):
        for n in ("automatic", "off", "eager"): x = _l(obs.get(s), n); rows.append(f"| {s} | {n} | " + " | ".join(str(x.get(c))[:260].replace("|", "/").replace("\n", " ") for c in k) + f" | {_p(obs.get(s), n if n == 'automatic' else 'after_' + n)} |")
    return "\n".join(rows + [""] + [f"{s}: plan Off {(obs.get(s) or {}).get('plan_off_gb')} GB, Eager {(obs.get(s) or {}).get('plan_eager_gb')} GB, {(obs.get(s) or {}).get('min')} min" for s in ("base", "head")])
