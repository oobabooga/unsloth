"""Criteria: with 62 GiB of RAM a real Radeon that shares the RAM goes from UD-Q3_K_XL to Q4_K; with 48 GiB it does not."""
TITLE = "MiniMax-H3 GGUF default on a real Radeon"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
Q3, Q4 = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf", "minimax_h3_fl2va_pruned-Q4_K.gguf"

def _both(o, key, want):
    p = o.get(key) or {}
    return p.get("load") == want and p.get("page") == want

def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}

def gates(obs):
    out = []
    for n, o in _states(obs).items():
        out.append((f"{n}: probe ran", not o.get("error") and bool(o.get("own_ram")), str(o.get("error"))[-300:]))
        out.append((f"{n}: Studio reads a Radeon", o.get("backend") == "rocm" and o.get("shares_ram") is True,
                    f"{o.get('backend')} shares_ram={o.get('shares_ram')} ram={o.get('ram_gib')}"))
    return out

def base_shows_defect(o):
    return _both(o, "ram_62", Q3) and _both(o, "ram_48", Q3)

def head_is_fixed(o):
    own = Q4 if (o.get("ram_gib") or 0) >= 59 else Q3
    return _both(o, "ram_62", Q4) and _both(o, "ram_48", Q3) and _both(o, "own_ram", own)

def table(obs):
    keys = ("backend", "shares_ram", "ram_gib", "own_ram", "ram_62", "ram_48")
    rows = ["| state | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    return "\n".join(rows + [f"| {n} | " + " | ".join(str(o.get(k)) for k in keys) + " |" for n, o in _states(obs).items()])
