"""Head turns the switch on for every launch, the replies equal the ones without it, no chat is slower than 0.95x."""
from statistics import median

TITLE = "Inkling 2 Mini on Strix Halo: step skip for every UD quant and without a drafter"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "linux", "discrete_gpu"]
FLOOR = 0.95


def _rows(o):
    for name, c in (o.get("configs") or {}).items():
        by = {arm: [r for r in c["runs"] if r["arm"] == arm] for arm in ("plan", "off")}
        for chat in (by["off"][0]["chats"] if by["off"] else {}):
            p, f = ([r["chats"].get(chat, {}) for r in by[arm]] for arm in ("plan", "off"))
            speed = [median(x.get("predicted_per_second") or 0 for x in side) for side in (p, f)]
            same = len({x.get("text") for x in p + f}) == 1
            same_off = len({x.get("text") for x in f}) == 1
            yield name, chat, p[0].get("prompt_n"), speed[0], speed[1], speed[0] / speed[1] if speed[1] else 0, same, same_off


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        runs = [r for c in (o.get("configs") or {}).values() for r in c["runs"]]
        ok = len(runs) >= 6 and all(r["ready"] and r.get("alive") and r["rocm_buffer"] and len(r["chats"]) == 4
                                    and not any("error" in c for c in r["chats"].values()) for r in runs)
        out.append((f"{n}: every server answered every chat on the GPU", ok, f"{len(runs)} starts"))
        out.append((f"{n}: the release reads the switch", bool(o.get("lib_reads_switch")), ""))
    return out


def table(obs):
    rows = ["| state | launch | switch | chat | prompt tokens | tok/s plan | tok/s off | ratio | same words |", "|---|---|---|---|---|---|---|---|---|"]
    for n in ("base", "head"):
        o = obs.get(n) or {}
        for name, chat, pn, a, b, r, same, same_off in _rows(o):
            rows.append(f"| {n} | {name} | {o['configs'][name]['plan_sets_switch']} | {chat} | {pn} | {a:.2f} | {b:.2f} | {r:.3f} | {same} (off runs: {same_off}) |")
    return "\n".join(rows)


def base_shows_defect(base):
    off = [n for n, c in base["configs"].items() if not c["plan_sets_switch"]]
    return bool(off), f"launches without the switch: {off}"


def state_is_fixed(name, o):
    unset = [n for n, c in o["configs"].items() if not c["plan_sets_switch"]]
    bad = [f"{n}/{c}" for n, c, _, _, _, r, same, _ in _rows(o) if r < FLOOR or not same]
    return not unset and not bad, f"not set: {unset}; slower or other words: {bad}"


def head_is_fixed(head):
    return state_is_fixed("head", head)
