TITLE = "GRPO currency fraction rewards and policy updates"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows"]


def gates(obs):
    return [(name, bool(v.get("hip") and v.get("gpu") and len(v.get("rows", [])) == 10
             and v.get("_probe_rc") == 0), str(v.get("gpu"))) for name, v in obs.items()
            if name in ("base", "head", "merge")]


def check(o, expected):
    return len(o["rows"]) == 10 and all(
        scores == [first, 1-first] and logits[1-first] > 0 > logits[first]
        for (scores, logits), first in zip(o["rows"], expected * 2))


def base_shows_defect(base):
    return check(base, [0, 0, 0, 0, 1])


def head_is_fixed(head):
    return check(head, [1, 1, 1, 0, 1])


def table(obs):
    return "\n".join(f"{k} {v.get('rows')}" for k,v in obs.items() if k in ("base","head","merge"))
