"""Informational: Windows CPU builds of the image engine compared."""
import json
TITLE = "sd.cpp Windows CPU builds, K-quant pictures"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; r = [json.loads(x[4:]) for x in b.get("sum", []) if x.startswith("REC ")]
    d = sorted({str(x["dll"]) for x in r})
    return [("ran", "DONE" in b.get("sum", []) and not b.get("error"), str(b.get("error"))[-300:]),
            ("AVX-512 VNNI library loaded in every run", bool(d) and all(any(k in x for k in ("cascadelake", "icelake", "cooperlake", "zen4")) for x in d), str(d))]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(str(x) for x in (obs.get("base") or {}).get("sum", []))
