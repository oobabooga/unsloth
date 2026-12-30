"""Kept memory plans with four input copies on ROCm (unslothai/llama.cpp#1073, unslothai/unsloth#23735).
Wiring and output only: the second device is the same GPU, so no speed is judged."""
TITLE = "ROCm: kept memory plans when a model is split over two devices"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "discrete_gpu", "linux", "windows", "multi_gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _later(run):
    return sum(t["new_plans"] for t in run["turns"][1:])


def _done(run):
    return not run.get("error") and len(run.get("turns", [])) == 4 and all(t["reply"].strip() for t in run["turns"])


def gates(obs):
    s = _states(obs)
    runs = [(n, m, r) for n, v in s.items() for m, r in (v.get("runs") or {}).items()]
    return [
        ("every state answered four turns with both models", len(runs) == 2*len(s) and all(_done(r) for *_, r in runs),
         "; ".join(f"{n}/{m}: {r.get('error') or len(r['turns'])}" for n, m, r in runs)),
        ("pipeline parallelism on, weights on ROCm0 and ROCm1", bool(runs) and all(r["pipeline"] and {"ROCm0", "ROCm1"} <= {b for b, _ in r["buffers"]} for *_, r in runs),
         "; ".join(f"{n}/{m}: {r['pipeline']} {r['buffers']}" for n, m, r in runs)),
        ("the switch is absent at base only", all(v.get("switch_in_source") == (n != "base") for n, v in s.items()), str({n: v.get("switch_in_source") for n, v in s.items()})),
        ("greedy replies equal in every state", len({str([[t["reply"] for t in r["turns"]] for _, r in sorted((v.get("runs") or {}).items())]) for v in s.values()}) == 1, "compared as text"),
    ]


def table(obs):
    rows = ["| state | model | new plans per turn | prompt tokens |", "|---|---|---|---|"]
    for n, v in _states(obs).items():
        for m, r in (v.get("runs") or {}).items():
            rows.append(f"| {n} | {m} | {[t['new_plans'] for t in r['turns']]} | {[t['prompt_n'] for t in r['turns']]} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return all(_later(r) >= 20 for r in base["runs"].values())


def head_is_fixed(head):
    return all(_later(r) <= 10 for r in head["runs"].values())
