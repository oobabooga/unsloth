"""Criteria: lowest free GPU memory of the Gemma 4 MTP launch, 512 (base) against 768 (head)."""
TITLE = "Gemma 4 on ROCm: lowest free memory"
MODE = "differential"
NEEDS = ["gpu"]


def _lows(s):
    return [r.get("lowest_free") for r in s["scenarios"].values()]


def gates(obs):
    out = []
    for n, s in obs.items():
        if n.startswith("_"):
            continue
        sc = s["scenarios"]
        out.append((f"{n}: every launch served", all(r.get("ready") and r.get("alive") for r in sc.values()), ""))
        drift = [abs(r.get("free_after_stop", 0) - r.get("ready_free", 0)) for r in sc.values()]
        out.append((f"{n}: nobody else moved the free memory", max(drift) <= 64, str(drift)))
    return out


def table(obs):
    rows = ["| state | scenario | target | free before | after load | lowest | tg tok/s |", "|---|---|---|---|---|---|---|"]
    for n, s in obs.items():
        if n.startswith("_"):
            continue
        for k, r in s["scenarios"].items():
            tg = [c.get("tg_tps") for c in r.get("cases", [])]
            rows.append(f"| {n} | {k} | {r.get('fit_target')} | {r.get('ready_free')} | {(r.get('after_load') or {}).get('now')} | {r.get('lowest_free')} | {tg} |")
    return "\n".join(rows)


def base_shows_defect(base):
    lows = _lows(base)
    return all(x is not None for x in lows) and min(lows) < 256


def head_is_fixed(head):
    lows = _lows(head)
    return all(x is not None for x in lows) and min(lows) >= 256
