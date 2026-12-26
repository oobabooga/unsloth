# SPDX-License-Identifier: AGPL-3.0-only
import math
TITLE = "Llama LoRA activation and adapter gradient parity"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
CASES = {act + "/" + mode for act in ("relu","gelu","silu") for mode in ("eager","compiled")}

def gates(obs):
    checks = []
    for state, o in obs.items():
        if state.startswith("_"):
            continue
        rows = o.get("rows", {})
        ok = o.get("_probe_rc",0) == 0 and bool(o.get("hip")) and o.get("device","").startswith("cuda") and set(rows) == CASES
        ok = ok and all(r["attention"] and r["grad"] > 0 and all(math.isfinite(r[k]) for k in ("grad","grad_error","output_error")) for r in rows.values())
        checks.append((state, bool(ok), str(sorted(rows))))
    return checks

def base_shows_defect(base):
    return all(r["fused"] and (k.startswith("silu") or (r["output_error"] > 0 and r["grad_error"] > 0)) for k,r in base["rows"].items())

def head_is_fixed(head):
    return all((r["fused"] and r["grad_error"] < 0.05) if k.startswith("silu") else (not r["fused"] and r["output_error"] == r["grad_error"] == 0) for k,r in head["rows"].items())

def table(obs):
    lines = ["| state | case | fused | max output error | relative gradient error | gradient norm |","|---|---|---|---|---|---|"]
    for state,o in obs.items():
        if not state.startswith("_"):
            for k,r in sorted(o.get("rows",{}).items()):
                lines.append(f"| {state} | {k} | {r['fused']} | {r['output_error']} | {r['grad_error']} | {r['grad']} |")
    return "\n".join(lines)
