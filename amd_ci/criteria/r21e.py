#!/usr/bin/env python3
"""Criteria for probes/r21e_probe.py."""
TITLE = "R21e: Studio pictures with a refused Triton library, C = allowed, P = refused with the change, T = refused today"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def _runs(obs): return [x for x in (obs.get("head") or {}).get("runs") or [] if x["arm"] != "D"]


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); ev = lambda x: " ".join(x.get("events") or [])
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("every arm made its pictures", len(q) >= 6 and not any(x.get("error") for x in q), str([(x["model"], x["arm"], x.get("error")) for x in q])),
            ("the library was refused in P and T only", all(("R21E_REFUSED" in ev(x)) == (x["arm"] != "C") for x in q), ""),
            ("P went on without the file, T lost Triton", all(("without that file" in ev(x)) == (x["arm"] == "P") and ("Triton cannot" in ev(x)) == (x["arm"] == "T") for x in q), "")]


def _med(v): v = sorted(v); return v[len(v) // 2] if v else 0


def head_is_worse(base, head):
    bad, text = False, []
    for m in ("klein", "zimage"):
        g = {k: [x for x in head.get("runs") or [] if x["model"] == m and x["arm"] == k] for k in "CPT"}
        if not (g["C"] and g["P"]): continue
        t = {k: _med([s for x in v for s in x["s"][2:]]) for k, v in g.items()}; same = all(x["hash"] == g["C"][0]["hash"] for x in g["P"]); bad |= t["P"] > 1.03 * t["C"]
        text.append(f"{m}: seconds C {t['C']} P {t['P']} T {t['T']}, P same pixels {same}, C repeats {all(x['hash'] == g['C'][0]['hash'] for x in g['C'])}, T same {[x['hash'] == g['C'][0]['hash'] for x in g['T']]}")
    return bad, "; ".join(text)


def table(obs):
    return "| n | model | arm | load s | first s | later s | pixels |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['model']} | {x['arm']} | {x.get('load_s')} | {(x['s'] or [None])[0]} | {x['s'][1:]} | {x['hash'][:3]} |" for x in _runs(obs))
