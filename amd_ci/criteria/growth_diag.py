"""Informational: every phase finished, and Unsloth's own DPO trainer was the one that ran. The numbers are read from the raw files."""
TITLE = "Step time and host memory over 400 steps (two repeats of the same code)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def ran(o, p):
    d = ((o or {}).get("phases") or {}).get(p) or {}
    return d.get("steps", 0) >= 300 and not d.get("error")


def own(o, p):
    return "unsloth" in str((((o or {}).get("phases") or {}).get(p) or {}).get("proof") or {}).lower()


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        for p in ("ours:dpo:fix:1", "ours:dpo:var:1", "trl:dpo:fix:1", "trl:dpo:var:1"):
            out.append((f"{s}: {p} ran", ran(o, p), str((o.get("phases") or {}).get(p))[-300:]))
        out.append((f"{s}: Unsloth's trainer in ours, not in trl", own(o, "ours:dpo:fix:1") and not own(o, "trl:dpo:fix:1"), "class and files in the proof"))
    return out


def head_is_worse(*a, **k):
    return False, "informational: read the raw files"


def table(obs):
    rows = ["| state | phase | steps | error |", "|---|---|---|---|"]
    for s, o in obs.items():
        for p, d in ((o or {}).get("phases") or {}).items():
            rows.append(f"| {s} | {p} | {d.get('steps')} | {(d.get('error') or '')[-80:].replace(chr(10), ' ').replace('|', '/')} |")
    return "\n".join(rows)
