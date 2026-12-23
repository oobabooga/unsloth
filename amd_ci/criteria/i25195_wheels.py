"""Criteria: informational map of SDPA correctness per ROCm torch wheel (probes/i25195_wheels_probe.py)."""
TITLE = "gfx1151 Linux: SDPA head 256 / 384 / 512 per ROCm torch wheel"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "linux", "nvidia", "discrete_gpu", "windows"]


def gates(obs):
    w = (obs.get("base") or {}).get("wheels") or {}
    out = [("wheels probed", bool(w), str(list(w)))]
    for k, v in w.items():
        f = v.get("forward_exp") or {}
        out.append((f"{k}: ran on gfx1151", str(f.get("arch", "")).startswith("gfx1151") and bool(f.get("rows")),
                    f"{f.get('torch')} rc {f.get('rc')} rows {len(f.get('rows') or [])} {v.get('error', '')[:300]}"))
    return out


def head_is_worse(base, head):
    return False, "no code under test: a map of the wheels"


def _bad(x):
    xs = x if isinstance(x, list) else [x]
    return any(i == "nonfinite" or (isinstance(i, float) and i > 0.05) for i in xs)


def table(obs):
    L = ["| wheel | hip | pass | shape | S | d | dtype | flash | efficient | math | default | default op | ms default / math |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in ((obs.get("base") or {}).get("wheels") or {}).items():
        for t in ("forward_exp", "backward_exp"):
            for r in (v.get(t) or {}).get("rows") or []:
                c = [f"**{r.get(n)}**" if _bad(r.get(n)) else str(r.get(n)) for n in ("flash", "efficient", "math", "default")]
                L.append(f"| {k} | {(v.get(t) or {}).get('hip')} | {t[:4]} | {r['shape']} | {r['S']} | {r['d']} | {r['dtype']} | "
                         + " | ".join(c) + f" | {','.join(x.replace('_scaled_dot_product_', '') for x in r.get('default_op') or [])} | "
                         f"{r.get('default_ms', '')} / {r.get('math_ms', '')} {r.get('error', '')} |")
        for t in ("accept_plain", "accept_exp"):
            L.append(f"| {k} | {t}: " + ", ".join(f"{r['d']}:{'F' if r.get('flash') else '-'}{'E' if r.get('efficient') else '-'}"
                     for r in (v.get(t) or {}).get("rows") or []) + " |||||||||||")
    return "\n".join(L)
