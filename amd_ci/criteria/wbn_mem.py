"""4-bit vision training on the stand-in: the change against its merge base, both run in the head state in turn."""
import re
import statistics as S
TITLE = "gfx1151: 4-bit vision memory on the stand-in"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia"]
def arm(obs, id, bs): return [v["r"] for k, v in ((obs or {}).get("runs") or {}).items() if k.startswith(f"{id}_bs{bs}_")]
def hot(r, a = 5): return S.median(r["times"][a:])
def peak(r): return r["train"]["peak_gb"]
def numbers(head):
    out = {}
    for id, bs in (("main", 5), ("new", 5), ("now", 5), ("main", 2), ("new", 2)):
        t = [hot(r) for r in arm(head, id, bs)]; c = [S.median(r["times"][1:5]) for r in arm(head, id, bs)]
        out[f"{id} bs{bs}"] = dict(first_steps = round(S.median(c), 4), hot = round(S.median(t), 4), hot_all = [round(x, 4) for x in t], peak = round(max(map(peak, arm(head, id, bs))), 2))
    return out
def gates(obs):
    head = obs.get("head") or {}; runs = head.get("runs") or {}
    ok = len(runs) == 24 and all(v.get("rc") == 0 and (v.get("r") or {}).get("ok") for v in runs.values())
    out = [("24 runs ended well", ok, ", ".join(f"{k}:{v.get('rc')}" for k, v in runs.items()))]
    if not ok: return out
    out.append(("each arm imported its own tree", all(("/main/unsloth/" in r["unsloth"]) == (id == "main") for id, bs in (("main", 5), ("new", 5), ("main", 2), ("new", 2)) for r in arm(head, id, bs)), arm(head, "new", 5)[0]["unsloth"]))
    out.append(("the new kernel ran at batch 2", all(r.get("hip_calls", 0) > 0 for r in arm(head, "new", 2)), str([r.get("hip_calls") for r in arm(head, "new", 2)])))
    t = [hot(r) for r in arm(head, "main", 5)]; out.append(("main repeats within 4 %", max(t) / min(t) < 1.04, str([round(x, 4) for x in t])))
    m = re.search(r"(\d+) passed", head.get("tests", "")); out.append(("tests ran", bool(m) and int(m.group(1)) > 100, m.group(0) if m else "none"))
    return out
def head_is_worse(base, head):
    n = numbers(head); bad = []
    if n["new bs5"]["hot"] > 1.01 * n["main bs5"]["hot"]: bad.append("batch 5 is slower")
    if n["new bs2"]["hot"] > 1.01 * n["main bs2"]["hot"]: bad.append("batch 2 is slower")
    if n["new bs2"]["peak"] > n["main bs2"]["peak"] - 1: bad.append("batch 2 does not save memory")
    if n["new bs5"]["peak"] > n["main bs5"]["peak"] + 0.1: bad.append("batch 5 takes more memory")
    if head.get("tests_rc"): bad.append("tests failed")
    return bool(bad), f"{bad or 'level or better'}: {n}"
