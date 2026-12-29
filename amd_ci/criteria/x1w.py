"""Video VAEs on the Radeon Winograd kernels: largest stored value inside, and the encoder's distance to 32 bit."""
TITLE = "Radeon 8060S: range and encoder accuracy of the Winograd convolutions"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; return [("ended", bool(h.get("done")) and not h.get("error"), str(h.get("error"))[-600:]), ("Winograd ran", bool(h.get("rows")) and all(r["calls"] > 0 for r in h["rows"] if r["wino"]), "")]
def head_is_worse(base, head): return False, "measurement"
def table(obs): return "\n".join(["```"] + [str(x)[:500] for x in (obs.get("head") or {}).get("rows", [])] + ["```"])
