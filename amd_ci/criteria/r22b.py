#!/usr/bin/env python3
"""Criteria for probes/r22b_probe.py: every clip of both trees reached the denoiser; the numbers are judged by hand."""
TITLE = "LTX-2.5 with a start frame: GPU memory of main and the change"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _clips(h): return [(x["n"], x["arm"], k) for x in (h or {}).get("runs") or [] for k in x["clips"]]


def gates(obs):
    c = _clips(obs.get("head")); return [("twelve clips rendered", len([1 for _, _, k in c if k.get("forwards") and not k.get("error")]) == 12, str([(n, m, k["name"], k.get("error")) for n, m, k in c])[:600])]


def head_is_worse(base, head): return False, "numbers only"


def table(obs):
    L = ["| arm | clip | s | peak MiB | above the forward's start, MiB | steps with one row per frame | mp4 | against the first arm | error |", "|" + "---|" * 9]
    return "\n".join(L + [f"| {n}{m} | {k['name']} | {k.get('s')} | {k.get('peak_mib')} | {k.get('above_mib')} | {k.get('rows_on')} | {k.get('mp4')} | {str({q: v for q, v in (k.get('against_first') or {}).items() if q != 'forward_max_diff'}) if isinstance(k.get('against_first'), dict) else k.get('against_first')} | {(k.get('error') or '')[:120]} |" for n, m, k in _clips(obs.get("head"))])
