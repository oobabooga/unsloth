"""The counters track memory in use on a real Windows APU, only raise the figure, and answer in milliseconds."""
TITLE = "Room for a video decode by the Windows counters"
MODE = "regression"
NEEDS = ["gpu"]
DIAGNOSTIC = True
G = 1024**3


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        out.append((f"{n}: probe ran", not o.get("error"), str(o.get("error"))[-300:]))
        out.append((f"{n}: ROCm APU with a LUID", bool(o.get("is_rocm") and o.get("unified") and o.get("luid")), str(o.get("name"))))
    return out


def table(obs):
    rows = ["| state | snap | driver free GiB | old figure | counters used | new figure |", "|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v / G:.2f}"
    for n, o in _states(obs).items():
        for t, s in (o.get("snaps") or {}).items():
            rows.append(f"| {n} | {t} | {f(s['driver'][0])} | {f(s['free_old'])} | {f(s.get('used'))} | {f(s.get('free_new'))} |")
        rows.append(f"| {n} | read ms | {o.get('read_ms')} | threads {o.get('threads_max_ms')} | busy {o.get('busy_max_ms')} | none {o.get('none_reads', 0)} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    s, bad = head.get("snaps") or {}, []
    for t, v in s.items():
        if v.get("used") is None or v.get("counted") is None:
            bad.append(f"{t}: no reading")
        elif v["free_new"] < v["free_old"] - G // 4:
            bad.append(f"{t}: lowered")
    if not bad:
        for up, ref in (("own_8g", "idle"), ("other_8g", "released")):
            grew = (s[up]["used"] - s[ref]["used"]) / G
            if not 7 < grew < 9.5:
                bad.append(f"{up}: counters moved {grew:.2f} GiB for 8")
        if head["read_ms"]["p99"] > 100 or not head.get("threads_max_ms"):
            bad.append(f"slow read {head['read_ms']}")
    return bool(bad), "; ".join(bad) or "counters track 8 GiB held here and elsewhere"
