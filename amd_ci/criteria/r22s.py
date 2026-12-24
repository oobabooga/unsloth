#!/usr/bin/env python3
"""Criteria for probes/r22s_probe.py: on the smaller PC main refuses the load, the change renders every clip without swap; numbers are judged by hand."""
TITLE = "LTX-2.5 on a Ryzen AI Max PC with less memory, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def _err(x): return x.get("error") or "; ".join(f"{k}: {v['error'][:200]}" for k, v in x["steps"].items() if v.get("error"))
def gates(obs):
    R = _runs(obs); small = [x for x in R if x["arm"][1] != "f"]
    return [("memory really held", all(any(b.get("event") == "holding" for b in x["ballast"]) and not any(b.get("event") == "released" for b in x["ballast"]) for x in small), str([x["ballast"] for x in small])[:600]),
            ("main refuses", all((x["steps"].get("load") or {}).get("error") for x in small if x["arm"][0] == "M"), str([_err(x) for x in small if x["arm"][0] == "M"])[:900])]
def head_is_worse(base, head):
    why = [f"{x['arm']}: {_err(x)}" for x in _runs({"head": head}) if x["arm"][0] == "P" and _err(x)]; return bool(why), "; ".join(why)[:1500] or "every clip rendered"
def table(obs):
    L = ["| arm | step | s | denoise steps | pool left, lowest | RAM available, lowest | swapped out | server torch | worker torch | result |", "|" + "---|" * 10]
    for x in _runs(obs):
        for n, v in x["steps"].items():
            m = [q for q in (v.get("mem") or {}).values() if isinstance(q, dict)]; low = lambda k: min((q[k] for q in m if k in q), default = ""); t = v.get("torch") or {}
            L.append(f"| {x['n']}{x['arm']} | {n} | {v.get('s')} | {v.get('steps_s')} | {low('pool_left')} | {low('available')} | {max((q.get('pswpout', 0) for q in m), default = '')} | {t.get('server')} | {t.get('worker')} | {str(v.get('error') or v.get('mp4') or v.get('incompatible_reason') or v.get('offload_policy') or v.get('end'))[:200].replace('|', '/')} |")
    L += ["", *(f"- {k}: {v}" for k, v in ((obs.get("head") or {}).get("compare") or {}).items())]; return "\n".join(L)
