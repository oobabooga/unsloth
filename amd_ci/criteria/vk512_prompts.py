#!/usr/bin/env python3
"""Long Gemma 4 E2B / E4B prompts on Windows Vulkan: slow shader at base, the 32 KiB variant at head."""

from __future__ import annotations

TITLE = "Gemma 4 E2B and E4B prompts, Radeon, Windows, Vulkan"
MODE = "differential"
NEEDS = ["gpu", "integrated_gpu", "discrete_gpu", "windows", "exclusive_gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _models(s):
    return s.get("models") or {}


def _starts(s):
    return [(m, x) for m, v in _models(s).items() for x in v["starts"]]


def _clean(x):
    return x.get("alive") and len(x["rows"]) == 8 and len(x["write"]) == 3 and not x.get("stopped_by_watcher")


def _right(s):
    rows = [r for _, x in _starts(s) for r in x["rows"]]
    return sum(r["right"] for r in rows), len(rows)


def gates(obs):
    st = _states(obs)
    return [
        ("every start finished", all(len(_starts(v)) == 4 and all(_clean(x) for _, x in _starts(v)) for v in st.values()),
         "; ".join(f"{n}: {[(m, x.get('alive'), len(x['rows']), x.get('error')) for m, x in _starts(v)]}" for n, v in st.items())),
        ("the model is on a Vulkan Radeon", all(x["vulkan_buffer"] and x["device"] and "AMD" in x["device"]
                                              for v in st.values() for _, x in _starts(v)),
         str({n: [x["device"] for _, x in _starts(v)][:1] for n, v in st.items()})),
    ]


def table(obs):
    out = ["| state | model | value | direct512 line | 8k tok/s | 30k tok/s | write tok/s | right answers |", "|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for m, d in _models(v).items():
            rows = [r for x in d["starts"] for r in x["rows"]]
            out.append(f"| {n} | {m} | {[x['value'] for x in d['starts']]} | {[x['shader_line'] for x in d['starts']]} | "
                       f"{d['median']['8k']} | {d['median']['30k']} | {d['median']['write']} | {sum(r['right'] for r in rows)}/{len(rows)} |")
    return "\n".join(out)


def base_shows_defect(base):
    return bool(_models(base)) and all(x["value"] is None and not x["shader_line"] for _, x in _starts(base))


def state_is_fixed(name, obs):
    s = obs
    ok = bool(_models(s)) and all(x["value"] == "2" and x["shader_line"] for _, x in _starts(s))
    return ok and _right(s)[0] >= _right(s)[1] - 1


def head_is_fixed(head):
    return state_is_fixed("head", head)
