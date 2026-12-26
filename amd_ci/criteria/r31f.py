#!/usr/bin/env python3
"""Criteria for probes/r31f_probe.py: a run counts only when both holds lived to its end."""
TITLE = "Video models on a Windows Ryzen AI PC with 64 GB, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def _err(x): return x.get("error") or "; ".join(f"{k}: {v['error'][:200]}" for k, v in x["steps"].items() if v.get("error"))
def gates(obs):
    R = _runs(obs); small = [x for x in R if x["arm"][0] in "MP"]; W = (obs.get("head") or {}).get("weights") or {}
    return [("the probe ended by itself", bool(R) and not (obs.get("head") or {}).get("error"), str((obs.get("head") or {}).get("error"))),
            ("both holds lived to the end", all(x.get("gpu_hold_alive") is not False and x.get("ram_hold_alive") for x in small), str([(x["arm"], x.get("held"), x.get("gpu_hold_alive"), x.get("ram_hold_alive")) for x in small])),
            ("main refuses", all((x["steps"].get("load") or {}).get("error") for x in small if x["arm"][0] == "M"), str([_err(x) for x in small if x["arm"][0] == "M"])[:900]),
            ("no server ended by itself", all(x.get("server_exit_before_stop") is None for x in R), str([(x["arm"], x.get("server_exit_before_stop")) for x in R])),
            ("no weight changed", not any(v["changed"] for v in W.values()), str(W)[:900])]
def head_is_worse(base, head):
    why = [f"{x['arm']}: {_err(x)}" for x in _runs({"head": head}) if x["arm"][0] in "PF" and _err(x)]; return bool(why), "; ".join(why)[:1500] or "every clip rendered"
def table(obs):
    L = ["| run | step | s | without the sums | denoise steps | GPU memory of all | free RAM, lowest | commit, highest | paged out | server torch | worker torch | GPU hold used s ago | result |", "|" + "---|" * 13]
    for x in _runs(obs):
        for n, v in x["steps"].items(): g = (v.get("mem") or {}).get; t = v.get("torch") or {}; L.append(f"| {x['n']}{x['arm']}@{x['gb']} | {n} | {v.get('s')} | {v.get('net_s')} | {v.get('steps_s')} | {g('adapter_max')} | {g('min_available')} | {g('commit_max')} | {g('pages_out')} | {t.get('server')} | {t.get('worker')} | {v.get('gpu_hold_beat_s_ago')} | {str(v.get('error') or v.get('mp4') or v.get('incompatible_reason') or v.get('offload_policy'))[:200].replace('|', '/')} |")
    h = obs.get("head") or {}; L += ["", *(f"- {n} {k}: {v}" for n in ("same_latents", "first", "weights") for k, v in (h.get(n) or {}).items())]; return "\n".join(L)
