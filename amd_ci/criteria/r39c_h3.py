#!/usr/bin/env python3
"""Criteria for probes/r39c_h3_probe.py: a MiniMax-H3 GGUF clip on the processor in an install without PyTorch; memory of the engine process."""
TITLE = "MiniMax-H3 GGUF on the processor, install without PyTorch: memory and seconds"
MODE = "differential"
NEEDS = []
def gates(obs):
    h = obs.get("head") or {}
    return [("server ran without PyTorch", h.get("torch_found") is False, str(h.get("torch_found"))), ("clip on the processor", (h.get("model") or {}).get("device") == "cpu", str((h.get("model"), h.get("load_error"), h.get("error")))[:900])]
def base_shows_defect(o): return bool((o or {}).get("skipped")), "not run on purpose"
def head_is_fixed(o):
    x = ((o or {}).get("asks") or {}).get("clip") or {}; return bool(x.get("done") and (o or {}).get("memory")), str({k: v for k, v in x.items() if k != "answer"})[:500]
def table(obs):
    h = obs.get("head") or {}; x = (h.get("asks") or {}).get("clip") or {}
    return "\n".join(["| process | own memory GiB | working set GiB | read GiB |", "|---|---|---|---|"] + [f"| {n} | {m.get('own_peak_gib')} | {m.get('rss_peak_gib')} | {m.get('read_gib')} |" for n, m in (h.get("memory") or {}).items()] + ["", f"{h.get('steps')} steps in {x.get('s')} s, load {h.get('load_s')} s"])
