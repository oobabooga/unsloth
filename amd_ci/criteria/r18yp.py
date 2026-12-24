#!/usr/bin/env python3
"""Criteria for probes/r18y_probe.py: pictures 1 and 2 at least 10% faster, load not slower. Read the table, not only the verdict."""
import statistics as S
TITLE = "R18y: ROCm tables stay on while the compile waits for picture 3 (M = main, T = tables early, P = tables and padded weights early, order M T P P T M)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia"]


def _rows(h):
    out = {}
    for x in h.get("runs") or []:
        if x.get("n") and x.get("arm") != "O" and len(x.get("pics") or []) == 3: out.setdefault(x["model"], {}).setdefault(x["arm"], []).append(x)
    return out


def _med(xs): return round(S.mean(xs), 2) if xs else None


def gates(obs):
    out = []
    for n, o in obs.items():
        if n.startswith("_"): continue
        out.append((f"{n}: a ROCm GPU", bool(o.get("gpu")) and o.get("hip") not in (None, "None"), str(o.get("gpu"))))
        if n == "head": out += [("arms are the two checkouts", (o.get("arms") or {}) == {"A": False, "B": True}, str(o.get("arms"))), ("both arms gave pictures", any(all(len(v.get(k, [])) == 2 for k in "MTP") for v in _rows(o).values()), str([x.get("error") for x in o.get("runs") or []])[:300])]
    return out


def base_shows_defect(base): return bool(base.get("gpu"))


def _gain(v, i, ref = "M", arm = "P"): return 1 - S.mean(x["pics"][i]["s"] for x in v[arm]) / S.mean(x["pics"][i]["s"] for x in v[ref])


def head_is_fixed(head):
    rows = _rows(head)
    return bool(rows) and all(len(v) == 3 and min(_gain(v, 0, "T"), _gain(v, 1, "T")) > 0 for v in rows.values())


def table(obs):
    h = obs.get("head") or {}; t = ["| model | start | load | picture 1 / 2 / 3 | median step | after last step | md5 | tier |", "|---|---|---|---|---|---|---|---|"]
    for x in h.get("runs") or []:
        q = x.get("pics") or []; st = x.get("status") or {}
        t.append(f"| {x.get('model')} | {x.get('n')}{x.get('arm')} | {x.get('load_s')} | {' / '.join(str(p['s']) for p in q)} | {' / '.join(str(round(S.median(p['steps']), 2)) if p.get('steps') else '-' for p in q)} | {' / '.join(str(p.get('after_last')) for p in q)} | {' '.join(p['md5'][:6] for p in q)} | {st.get('dtype')} {st.get('transformer_quant')} {st.get('offload_policy')} {x.get('error') or ''} |")
    for m, v in _rows(h).items():
        if len(v) == 3: t.append(f"\n{m}, less time than main, pictures 1 / 2 / 3: tables " + " / ".join(f"{_gain(v, i, arm = 'T'):+.1%}" for i in range(3)) + "; tables and padding " + " / ".join(f"{_gain(v, i):+.1%}" for i in range(3)))
    t.append("\n| model | start | padding | torch MiB after each picture: allocated, reserved, highest allocated, highest reserved | out of memory lines |\n|---|---|---|---|---|")
    for x in h.get("runs") or []: t.append(f"| {x.get('model')} | {x.get('n')}{x.get('arm')} | {x.get('pad')} | {[p.get('mib') for p in x.get('pics') or []]} | {x.get('oom_lines')} |")
    return "\n".join(t)
