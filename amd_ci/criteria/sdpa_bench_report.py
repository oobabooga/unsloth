"""Criteria: the head's chunked math SDPA was timed on a Radeon in every row."""
TITLE = "Chunked math attention against one call (timing report)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu"]


def gates(obs):
    return [(f"{n}: ran on gfx1151", "gfx1151" in str((obs.get(n) or {}).get("arch")), str((obs.get(n) or {}).get("arch"))) for n in ("base", "head")]


def table(obs):
    rows = ["| state | dtype | H/KV/D | T | arm | fwd ms | train ms | spread | peak MiB | err |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, o in obs.items():
        for r in (o or {}).get("rows", []):
            for n, x in r["arms"].items():
                c = [x, "", "", "", ""] if isinstance(x, str) else [x["fwd_ms"], x["train_ms"], x["spread"], x["peak_mib"], x["err"]]
                rows.append(f"| {s} | {r['dtype']} | {r['heads']}/{r['kv']}/{r['d']} | {r['T']} | {n} | " + " | ".join(map(str, c)) + " |")
    return "\n".join(rows)


def head_is_worse(base, head):
    ok = head.get("chunked") and head.get("rows")
    return (not ok, "timed" if ok else "head has no chunked path")


def state_is_fixed(name, o):
    return True, "report only"
