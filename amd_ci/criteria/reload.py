#!/usr/bin/env python3
"""Criteria for probes/reload_probe.py: the table of the script itself."""
TITLE = "Unsloth Studio without PyTorch, a picture model loaded again, Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _l(obs): return (obs.get("head") or {}).get("lines") or []
def gates(obs): return [("the script came to its end", any(l.startswith("DONE exit") for l in _l(obs)), str(_l(obs)[-2:])[:600])]
def head_is_worse(base, head):
    v = [l for l in head.get("lines") or [] if l.startswith("VERDICT")]; return not (v and v[-1].startswith("VERDICT MEASURED")), str(v[-1:])[:900]
def table(obs):
    t = [l[6:] for l in _l(obs) if l.startswith("TABLE")]; return "\n".join([t[0], "|" + "---|" * 13, *t[1:]] if t else ["no table"]) + "\n\n" + "\n".join("- " + l for l in _l(obs) if l.startswith(("PIXELS", "ANSWER", "REPAIR", "COUNTED", "HUB", "LOG ERR", "VERDICT", "DONE")) or " INSTALL " in l or " VERSION " in l or " PICKS " in l or "CLIP PLAN" in l or " NOTES " in l or "LOG ERROR " in l)[:9000]
