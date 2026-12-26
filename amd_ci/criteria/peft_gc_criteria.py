#!/usr/bin/env python3
"""Criteria for peft_gc_probe.py. Defect: get_peft_model searches the whole heap two or more times.
Fixed: at most one whole search, and memory, freed garbage, LoRA weights and losses as in the old arms (base + switch off).
Seconds are shown, never judged."""
import statistics
TITLE = "get_peft_model garbage collections, memory, LoRA weights and losses, old against new"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "nvidia"]
CALLS = ("first", "second", "late", "embed")

def arms(o, *names): return [r for r in o["arms"] if r and r["arm"] in names]
def calls(r): return [r[k] for k in CALLS] + r["repeat"]
def values(r):
    out = {f"{k}.{m}": r[k][m] for k in CALLS for m in ("peak", "alloc", "reserved", "lora", "frozen")}
    for k in CALLS:
        for m in ("alloc", "reserved"): out[f"{k}.after_full_gc.{m}"] = r[k]["after_full_gc"][m]
    for k in ("after_delete", "after_delete2"):
        for m in ("alloc", "reserved"): out[f"{k}.{m}"] = r[k][m]
    for k in ("garbage_freed", "model_freed", "old_alive_after_load", "train_peak"): out[k] = r[k]
    for n, l in enumerate(r["loss"]): out[f"loss.{n + 1}"] = l
    return out

def compare(old, new):
    """Rows (key, old values, new values, ok). Equal old arms demand equality; unequal ones allow their own range plus half of it."""
    old, new, rows = [values(r) for r in old], [values(r) for r in new], []
    for k in old[0]:
        a, b = [v[k] for v in old], [v[k] for v in new]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in a + b):
            slack = (max(a) - min(a)) / 2; ok = all(min(a) - slack <= v <= max(a) + slack for v in b)
        else: ok = set(map(str, b)) <= set(map(str, a))
        rows.append((k, a, b, ok))
    return rows

_base = {}
def gates(obs):
    b, h = obs["base"], obs["head"]; _base.update(b); every = b["arms"] + h["arms"]
    done = all(every) and [r["arm"] for r in b["arms"]] == ["old"] * 2 and [r["arm"] for r in h["arms"]] == ["off", "on"] * 2
    out = [("every arm finished", bool(done), str([(r or {}).get("arm") for r in every]))]
    if not done: return out
    out += [("ROCm card gfx1151", all(r["hip"] and "gfx1151" in r["arch"] for r in every), every[0]["gpu"]),
            ("same model and versions in all arms", len({r["model"] + str(r["versions"]) for r in every}) == 1, every[0]["model"] + " " + str(every[0]["versions"])),
            ("only the head has the new scope", not any(r["has_scope"] for r in b["arms"]) and all(r["has_scope"] for r in h["arms"]), ""),
            ("garbage was alive before the call", all(r["garbage_alive_before"] and r["model_alive_before"] for r in every), ""),
            ("old arms free the garbage", all(r["garbage_freed"] and r["model_freed"] for r in b["arms"] + arms(h, "off")), ""),
            ("10 losses", all(len(r["loss"]) == 10 for r in every), "")]
    return out

def base_shows_defect(b): return all(c["whole"] >= 2 for r in b["arms"] for c in calls(r))
def head_is_fixed(h):
    on = arms(h, "on")
    few = all(c["whole"] <= 1 and c["passes"] > c["whole"] and not c["frozen"] for r in on for c in calls(r))
    return few and all(r["garbage_freed"] and r["model_freed"] for r in on) and all(ok for *_, ok in compare(_base["arms"] + arms(h, "off"), on))

def table(obs):
    b, h = obs["base"], obs["head"]; groups = [("base 1", b["arms"][:1]), ("base 2", b["arms"][1:])] + [(f"{r['arm']} {n // 2 + 1}", [r]) for n, r in enumerate(h["arms"])]
    groups += [("all old", b["arms"] + arms(h, "off")), ("all new", arms(h, "on"))]
    fmt = lambda v: f"{statistics.median(v):.3f} ({min(v):.3f} to {max(v):.3f}, n={len(v)})"
    rows = ["| arm | seconds | CPU seconds | of it gc | whole searches | collections |", "|---|---|---|---|---|---|"]
    for name, rs in groups:
        c = [x for r in rs for x in calls(r)]
        rows.append(f"| {name} | {fmt([x['sec'] for x in c])} | {fmt([x['cpu_sec'] for x in c])} | {fmt([x['gc_sec'] for x in c])} | {sorted({x['whole'] for x in c})} | {sorted({x['passes'] for x in c})} |")
    rows += ["", "| value | old (base, base, off, off) | new (on, on) | ok |", "|---|---|---|---|"]
    for k, a, n, ok in compare(b["arms"] + arms(h, "off"), arms(h, "on")):
        rows.append(f"| {k} | {a[0] if len(set(map(str, a))) == 1 else a} | {n[0] if len(set(map(str, n))) == 1 else n} | {'yes' if ok else 'NO'} |")
    return "\n".join(rows)
