#!/usr/bin/env python3
"""Criteria for probes/r26be_probe.py: every run asked for finished and ran its own code."""
TITLE = "Four pictures in one request against single pictures, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return [x for s in ("base", "head") for x in (obs.get(s) or {}).get("runs") or []]
def gates(obs): return [("probe ran", bool(_runs(obs)), "")]
def _bad(x): return str(x.get("error") or x.get("cut") or "not finished")[-300:] if x.get("error") or x.get("cut") or not x.get("done") else "" if x["change"] == (x["arm"] != "main") else "wrong tree"
def head_is_worse(base, head):
    why = [f"{x['word']}: {_bad(x)}" for x in _runs({"base": base, "head": head}) if _bad(x)]
    return bool(why), "; ".join(why) or "all measured"
def table(obs):
    rows = ["| run | single (s) | request of 4 (s per picture) | peak MiB single / 4 | attention |", "|---|---|---|---|---|"]
    for x in _runs(obs):
        q = [k for k in x.get("pics") or [] if not k["name"].startswith("warm")]; s, b = [k for k in q if k["n"] == 1], [k for k in q if k["n"] > 1]
        rows.append(f"| {x['word']} | {[k['per_picture_s'] for k in s]} | {[k['per_picture_s'] for k in b]} | {max([k['peak_mib'] for k in s] or [0])} / {max([k['peak_mib'] for k in b] or [0])} | {(x.get('status') or {}).get('attention_backend')} {str(x.get('error') or '')[-200:]} |".replace("\n", " "))
    return "\n".join(rows)
