#!/usr/bin/env python3
"""Criteria for probes/r42v_torch_probe.py."""
TITLE = "FastWan 2.2 5B GGUF in Unsloth Studio with PyTorch, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _c(o): return ((o or {}).get("result") or {}).get("cases") or []
def gates(obs): return [("four cases ran", len(_c(obs.get("head"))) == 4, str((obs.get("head") or {}).get("lines", [])[-3:])[:900])]
def head_is_worse(base, head):
    bad = [c for c in _c(head) if not c.get("ok") or c["clip"]["steps"] != 3 or c["clip"]["guidance"] != 1.0]
    return bool(bad) or not _c(head), str(bad)[:900]
def table(obs):
    return "| case | engine | load s | clip s | steps | guidance | error |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {c['case']} | {c.get('engine')} | {c.get('load_s')} | {c.get('clip_s')} | {(c.get('clip') or {}).get('steps')} | {(c.get('clip') or {}).get('guidance')} | {c.get('error', '')[:300]} |" for c in _c(obs.get("head")))
