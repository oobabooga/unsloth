TITLE = "Triton start on Windows: signed helper, helper compiled here, helper refused"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia"]
def _good(a): return bool(a.get("on") and a.get("kernel_ok"))
def gates(obs):
    s = {n: v for n, v in obs.items() if not n.startswith("_")}
    return [("every arm finished", all("error" not in a for v in s.values() for a in v["arms"].values()), str({n: {m: a.get("error") for m, a in v["arms"].items()} for n, v in s.items()})),
            ("the signed wheel is installed", all(v["arms"]["signed"].get("signed_wheel") for v in s.values()), ""),
            ("the refusal happened", all(v["arms"]["refused"]["library"] for v in s.values()), "")]
def table(obs):
    rows = ["| state | arm | Triton on | kernel right | library asked for | launch | start s | reason |", "|---|---|---|---|---|---|---|---|"]
    for n, v in obs.items():
        if n.startswith("_"): continue
        for label, arms in ((n, v["arms"]), ("submitted", v.get("submitted") or {})):
            for m, a in arms.items():
                rows.append(f"| {label} | {m} | {a.get('on')} | {a.get('kernel_ok')} | {a.get('library')} | {a.get('launch')} | {a.get('guard_s')} | {a.get('reason') or a.get('error') or ''} |")
        if v.get("submitted_error"): rows.append(f"| submitted | {v['submitted_error']} | | | | | | |")
    return "\n".join(rows)
def base_shows_defect(base): return not base["arms"]["refused"].get("on")
def head_is_fixed(head):
    a = head["arms"]
    return all(map(_good, a.values())) and a["signed"]["library"] == ["signed"] and a["refused"]["launch"] in ("function", "method") and a["refused"]["guard_s"] < 30
