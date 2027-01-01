#!/usr/bin/env python3
"""Criteria for probes/r49k_probe.py: a table per server. A measurement: it passes when the steps ran."""
TITLE = "Commit memory of an image model on Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _s(obs): return (obs.get("head") or {}).get("servers") or []
def gates(obs):
    if (obs.get("head") or {}).get("heap"): return [("heap lines", True, str(len(obs["head"]["heap"])))]
    return [("steps ran", bool(_s(obs)) and all(x.get("steps") for x in _s(obs)), str([len(x.get("steps") or []) for x in _s(obs)])), ("a picture", any(d.get("px") for x in _s(obs) for d in x["steps"]), "")]
def head_is_worse(base, head):
    bad = [f"{x['n']} {d['step']}: {d['error'][:200]}" for x in head.get("servers") or [] for d in x["steps"] if d.get("error")] + [str(x["error"])[:300] for x in head.get("servers") or [] if x.get("error")]
    return bool(bad), "; ".join(bad) or "measured"
def table(obs):
    if (obs.get("head") or {}).get("heap"): return "\n".join(str({k: v for k, v in x.items() if k != "verbose"}) + "\n" for x in obs["head"]["heap"])
    f = ("commit_used", "ram_free", "server_private", "view_copy", "view_file", "view_private", "children", "children_private"); rows = ["| server | step | s | peak commit | lowest RAM | " + " | ".join("after: " + k for k in f) + " |", "|" + "---|" * (5 + len(f))]
    for x in _s(obs):
        rows.append(f"| {x['n']} | start {x.get('tree', '')} {x.get('env') or ''} {x.get('hold') or ''} {'job limit ' + str(x['job_limit']) if x.get('job_limit') else ''} {'DIED ' + str(x['died']) if 'died' in x else ''} | | | | " + " | ".join(str((x.get("started") or {}).get(k, "")) for k in f) + " |")
        for d in x["steps"]: rows.append(f"| {x['n']} | {d['step']} {d.get('transformer_quant') or ''} {d.get('px') or ''} {str(d.get('error') or '')[:120]} | {d.get('s')} | {d.get('commit_peak', '')}{' (own peak ' + str(d['job_peak']) + ')' if d.get('job_peak') else ''} | {d.get('ram_low', '')} | " + " | ".join(str((d.get("after") or {}).get(k, "")) for k in f) + " |")
    return "\n".join(rows + ["", f"Machine: {(obs.get('head') or {}).get('host')}"])
