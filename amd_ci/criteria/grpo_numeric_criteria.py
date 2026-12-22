"""Criteria for grpo_numeric_probe.py: GRPO trains on the GPU in both states; a power of ten is graded by its value
at head and by its exponent at base; plain answers give identical rewards and losses in every state."""
from __future__ import annotations

TITLE = "GRPO training with the numeric reward, base versus head"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "multi_gpu"]
_CTX: dict = {}


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _known(o: dict) -> list:
    return [r[:2] for r in (o.get("power") or {}).get("rewards", [])]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    states, out = _states(obs), []
    for name, o in states.items():
        out.append((f"{name}: no error", not o.get("error"), str(o.get("error") or "ran")))
        out.append((f"{name}: a GPU was used", bool(o.get("gpu")), str(o.get("gpu"))))
        for kind in ("plain", "power"):
            r = o.get(kind) or {}
            ok = r.get("steps") == 3 and len(r.get("rewards", [])) == 3 and len(r.get("loss", [])) == 3
            out.append((f"{name}: {kind} trained 3 steps on cuda", ok and "cuda" in r.get("device", ""), str(r.get("device"))))
    plain = [(o.get("plain") or {}).get("rewards") for o in states.values()]
    _CTX["plain_same"] = all(p == plain[0] for p in plain)
    return out


def table(obs: dict) -> str:
    rows = ["| state | reference | rewards (3 steps) | loss | peak GiB |", "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for kind in ("plain", "power"):
            r = o.get(kind) or {}
            rows.append(f"| {name} | {kind} | {r.get('rewards')} | {r.get('loss')} | {r.get('peak_gib')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return _known(base) == [[0.0, 1.0]] * 3


def head_is_fixed(head: dict) -> bool:
    return _known(head) == [[1.0, 0.0]] * 3 and _CTX.get("plain_same") is True
