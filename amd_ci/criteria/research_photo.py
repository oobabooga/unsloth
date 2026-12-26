TITLE = "Studio photo and screenshot token counts on Gemma 4"
MODE = "regression"
NEEDS = ["gpu", "rocm"]

def gates(obs):
    checks = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        checks.append((name + " used ROCm and finite GPU pixels", bool(o.get("hip")) and o.get("pixels") == [[True, True]] * 4, str(o.get("pixels"))))
        checks.append((name + " measured two images", len(o.get("counts", [])) == 2, str(o.get("counts"))))
    base = (obs.get("base") or {}).get("counts", [])
    checks.append(("Base reproduced screenshot sizing on photos", bool(base) and all(s == p > 280 >= ref > 0 for s,p,ref in base), str(base)))
    return checks

def table(obs):
    return "\n".join(f"{k} (screenshot, photo, processor) {v.get('counts')}" for k,v in obs.items() if isinstance(v, dict))

def head_is_worse(base, head):
    ok = all(s == old and p == ref == oldref and 0 < ref <= 280 < s for (s,p,ref),(old,_,oldref) in zip(head["counts"], base["counts"]))
    return not ok, table(dict(base=base, head=head))

def state_is_fixed(name, o):
    return len(o.get("counts", [])) == 2 and all(0 < p == ref <= 280 < s for s,p,ref in o["counts"]), str(o.get("counts"))
