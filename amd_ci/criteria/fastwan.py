#!/usr/bin/env python3
"""Criteria for probes/fastwan_probe.py: the table of the script itself."""
TITLE = "FastWan 2.2 5B GGUF in Unsloth Studio without PyTorch, Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _l(obs): return (obs.get("head") or {}).get("lines") or []
def gates(obs): return [("the script came to its end", any(l.startswith("DONE exit") for l in _l(obs)), str(_l(obs)[-2:])[:600])]
def head_is_worse(base, head):
    v = [l for l in head.get("lines") or [] if l.startswith("VERDICT")]; return not (v and v[-1].startswith("VERDICT PASS")), str(v[-1:])[:900]
def table(obs):
    return "| step | seconds | steps | result |\n|---|---|---|---|\n" + "\n".join(l[6:] for l in _l(obs) if l.startswith("TABLE")) + "\n\n" + "\n".join("- " + l for l in _l(obs) if l.startswith(("VERDICT", "DONE")) or " PLAN " in l or " ENGINE " in l or "LOG ERROR " in l)[:9000]
