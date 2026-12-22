"""Criteria: does describing an image with Muse Glimmer return a sentence?"""
TITLE = "Muse Glimmer image descriptions, base versus head"
MODE = "differential"
NEEDS = ["gpu", "exclusive_gpu"]


def _describe(o):
    return [r for r in o.get("rows", []) if r["kind"] == "_DESCRIBE_PROMPT"]


def gates(obs):
    st = {n: o for n, o in obs.items() if not n.startswith("_")}
    return [("server ran on the GPU in every state", all((o.get("server") or {}).get("on_gpu") and o["server"]["ready"] for o in st.values()), str({n: o.get("server") for n, o in st.items()})),
            ("every request was answered", all(len(o.get("rows", [])) == 5 and not any("error" in r for r in o["rows"]) for o in st.values()), "")]


def table(obs):
    out = ["| state | request | image | budget | tokens | finish | answer |", "|---|---|---|---|---|---|---|"]
    for n, o in obs.items():
        if not n.startswith("_"):
            for r in o.get("rows", []):
                text = " ".join(r.get("content", r.get("error", "")).split())[:200].replace("|", "/")
                out.append(f"| {n} | {r['kind']} | {r['image']} | {r['max_tokens']} | {r.get('tokens')} | {r.get('finish')} | {text or '(empty)'} |")
    return "\n".join(out)


def base_shows_defect(base):
    return any(not r.get("content") for r in _describe(base))


def head_is_fixed(head):
    rows = _describe(head)
    return len(rows) == 3 and all(r.get("content") and r.get("finish") == "stop" for r in rows)
