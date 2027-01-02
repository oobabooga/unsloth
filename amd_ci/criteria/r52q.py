"""INT8 attention on Radeon cards under Windows: builds, runs, and the check at the load."""
TITLE = "INT8 attention under Windows on Radeon"
MODE = "regression"
NEEDS = []
def _r(obs, m): return [v for k, v in sorted(((obs.get("head") or {}).get("runs") or {}).items()) if k.split("_")[1] == m]
def gates(obs):
    h = obs.get("head") or {}; off, on, slow, wrong = (_r(obs, m) for m in ("off", "on", "slow", "wrong")); runs = list((h.get("runs") or {}).values()); pic = {p[0] for r in off for p in r.get("pics", [])[1:]}
    log = str((h.get("build") or {}).get("log")); built = ("the kernels of the other chips build here, read from the binaries", "RESULT PASS" in log and log.count("-> ok") == 5, "; ".join(x for x in log.splitlines() if x.startswith("CHIP"))[-900:])
    if h.get("only") == "build": return [built]
    return [("every run ended without an error", len(runs) == 7 and not any(r.get("error") for r in runs), str([r.get("error", "")[-200:] for r in runs if r.get("error")])), built,
            ("INT8 attention ran when asked for", bool(on) and all((r.get("engaged") or 0) + (r.get("routed") or 0) > 0 for r in on), ""), ("switched off, none ran", bool(off) and all((r.get("engaged") or 0) + (r.get("routed") or 0) == 0 for r in off), ""),
            ("a slow kernel is refused", bool(slow) and all(r.get("bent_calls") and (r.get("engaged") or 0) + (r.get("routed") or 0) == 0 for r in slow), ""), ("a wrong kernel is refused", bool(wrong) and all(r.get("bent_calls") and (r.get("engaged") or 0) + (r.get("routed") or 0) == 0 for r in wrong), ""),
            ("after a refusal the picture is the one without INT8 attention", len(pic) == 1 and {p[0] for r in slow + wrong for p in r.get("pics", [])[1:]} == pic, str(pic))]
def head_is_worse(base, head): return False, "judged by the gates"
def table(obs):
    o = ["| run | seconds per picture | INT8 attention modules | pictures |", "|---|---|---|---|"]
    for k, r in ((obs.get("head") or {}).get("runs") or {}).items(): o.append(f"| {k} | {[p[1] for p in r.get('pics', [])]} | {r.get('engaged')} / {r.get('routed')} | {[p[0][:5] for p in r.get('pics', [])]} |")
    return "\n".join(o)
