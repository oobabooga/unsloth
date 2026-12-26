#!/usr/bin/env python3
"""Criteria for probes/r26x_probe.py: LTX-2.5 on a 64 GB PC whose desktop uses more GPU memory, text connectors read from their file (change) against blocks streamed from RAM (main)."""
TITLE = "Video models on a Ryzen AI PC with less memory, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _runs(obs): return (obs.get("head") or {}).get("runs") or []
def _err(x): return x.get("error") or "; ".join(f"{k}: {v['error'][:200]}" for k, v in x["steps"].items() if v.get("error"))
def _way(x):
    e = " ".join(x.get("events") or [])
    return x["way"] if x.get("way") else "staged" if "the encoder streams from its file" in e else "streamed" if "ordinary RAM and stream" in e else "neither"
def gates(obs):
    R = _runs(obs); small = [x for x in R if x["arm"][1] != "f"]; W = (obs.get("head") or {}).get("weights") or {}; big = [x for x in small if x["arm"][2] != "w"]
    clips = [(x["arm"], q, v) for x in R for q, v in x["steps"].items() if v.get("mp4")]
    return [("the probe ended by itself", not (obs.get("head") or {"error": "nothing"}).get("error") and bool(R), str((obs.get("head") or {}).get("error"))),
            ("memory really held", all(any(b.get("event") == "holding" for b in x["ballast"]) and not any(b.get("event") == "released" for b in x["ballast"]) for x in small), str([x["ballast"] for x in small])[:600]),
            ("every load took its expected way", all(_way(x) == {"Pz": "staged", "Mz": "staged", "Ps": "staged", "Ms": "staged", "Pt": "connectors", "Pu": "connectors", "Pe": "connectors"}.get(x["arm"][:2], "streamed") for x in big), str([(x["arm"], _way(x)) for x in big])),
            ("later starts downloaded nothing", not any(x.get("disk_fetched_gb") for x in R[1:]), str([x.get("disk_fetched_gb") for x in R])),
            ("weights summed before and after every clip", "R23V_NOSUM" in str((obs.get("head") or {}).get("env")) or all(set(v.get("sums") or {}) == {"before", "after"} for _a, _q, v in clips), str([(a, q, v.get("sum_errors")) for a, q, v in clips])[:600]),
            ("no denoiser or encoder weight changed", not any(c[2].startswith(("transformer", "text_encoder", "connectors")) for v in W.values() for c in v["changed"]), str(W)[:900])]
def head_is_worse(base, head):
    why = [f"{x['arm']}: {_err(x)}" for x in _runs({"head": head}) if x["arm"][0] in "PQ" and x["arm"][1] != "q" and _err(x)]; why += [f"{x['arm']}: a 32 GB PC downloaded before it refused" for x in _runs({"head": head}) if x["arm"][:2] == "Pq" and (not x["steps"].get("plan", {}).get("incompatible_reason") or x.get("disk_after") != x.get("disk_before"))]; return bool(why), "; ".join(why)[:1500] or "every clip rendered"
def table(obs):
    L = ["| arm | step | s | without the sums | slowest answer of the server | denoise steps | pool left, lowest | RAM available, lowest | swapped out | server torch | worker torch | result |", "|" + "---|" * 12]
    for x in _runs(obs):
        for n, v in x["steps"].items():
            m = [q for q in (v.get("mem") or {}).values() if isinstance(q, dict)]; low = lambda k: min((q[k] for q in m if k in q), default = ""); t = v.get("torch") or {}
            L.append(f"| {x['n']}{x['arm']} | {n} | {v.get('s')} | {v.get('net_s') if v.get('mp4') else ''} | {(v.get('answers') or {}).get('max', '')} | {v.get('steps_s')} | {low('pool_left')} | {low('available')} | {max((q.get('pswpout', 0) for q in m), default = '')} | {t.get('server')} | {t.get('worker')} | {str(v.get('error') or v.get('mp4') or v.get('incompatible_reason') or v.get('offload_policy') or v.get('end'))[:200].replace('|', '/')} |")
    h = obs.get("head") or {}; L += ["", *(f"- {n} {k}: {v}" for n in ("compare", "same_latents", "weights") for k, v in (h.get(n) or {}).items())]; return "\n".join(L)
