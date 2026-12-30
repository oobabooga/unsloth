"""Kept memory plans with four input copies on ROCm (unslothai/llama.cpp#1073, unslothai/unsloth#23735).
Wiring and output only: the second device is the same GPU, so no speed is judged."""
TITLE = "ROCm: kept memory plans when a model is split over two devices"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "discrete_gpu", "linux", "windows", "multi_gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


HYBRID = "Qwen3.5-0.8B"  # its steps change shape; plain Qwen3-0.6B never re-plans


def _made(run):
    return sum(int(x) for x in run["reallocs"][-1])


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
    rows = ["| state | model | reallocs so far, per turn | new plans per turn | prompt tokens |", "|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for m, r in (v.get("runs") or {}).items():
            rows.append(f"| {n} | {m} | {r['reallocs']} | {[t['new_plans'] for t in r['turns']]} | {[t['prompt_n'] for t in r['turns']]} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return _made(base["runs"][HYBRID]) >= 20


def head_is_fixed(head):
    return _made(head["runs"][HYBRID]) <= 12
