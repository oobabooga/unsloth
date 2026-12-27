#!/usr/bin/env python3
"""python table.py rows.jsonl : per model and window, only chats that every side of the cell has"""
import collections, json, statistics as S, sys
R = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8")]; cells = collections.OrderedDict()
for r in R:
    if "case" in r: cells.setdefault((r["model"].split("/")[1], r["ctx"]), collections.OrderedDict()).setdefault(r["side"], {})[r["case"], r["seed"]] = r
    elif not r.get("loaded"): print("NOT LOADED", r)
for (m, ctx), sides in cells.items():
    both = set.intersection(*(set(v) for v in sides.values())); print(f"\n## {m} {ctx}: {len(both)} chats on every side ({ {s: len(v) for s, v in sides.items()} })")
    print("| side | right | no answer | errors | ended by limit | raw calls | s per chat | first text after a tool, s | read | reused | tok/s | compactions | calls | peak GB |\n|" + "---|" * 14)
    for s, v in sides.items():
        x = [v[k] for k in both]; f = [q["first"] for r in x for t in r.get("turns", []) for q in t["rounds"][1:] if q["first"] is not None]; read, reused = (sum(r.get(k) or 0 for r in x) for k in ("read", "reused")); ms = sum(r.get("wrote_ms") or 0 for r in x)
        print("|", " | ".join(map(str, (s, f"{sum(r['right'] for r in x)} of {sum(r['of'] for r in x)}", sum(int(r["empty"]) for r in x), sum(bool(r["err"]) for r in x), sum(bool(r.get("late")) for r in x), sum(bool(r.get("leak")) for r in x), round(sum(r["secs"] for r in x) / max(len(x), 1), 1), f"{S.median(f):.2f}" if f else "-", read, f"{100 * reused / max(read + reused, 1):.0f} %", f"{1000 * sum(r.get('wrote') or 0 for r in x) / ms:.0f}" if ms else "-", sum(r.get("cuts") or 0 for r in x), sum(r.get("calls") or 0 for r in x), max([r.get("peak_gb") or 0 for r in x] or [0])))), "|")
    for k in sorted(both): print("  ", k[0], k[1], {s: f"{v[k]['right']}/{v[k]['of']} {v[k]['secs']}s" + (" EMPTY" if v[k]["empty"] else "") + (" ERR" if v[k]["err"] else "") + (" LATE" if v[k].get("late") else "") for s, v in sides.items()})
