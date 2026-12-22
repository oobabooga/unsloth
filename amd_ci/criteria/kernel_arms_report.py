"""Report for probes/kernel_arms_probe.py: two passes of the same kernels, no pass or fail of its own."""
import statistics

TITLE = "Generated kernels, two passes on one card"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "exclusive_gpu", "nvidia"]


def _states(obs): return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    return [(f"{n}: kernels ran on the GPU", sum("ms" in r for r in (o.get("results") or {}).values()) >= 10, str(o.get("env"))) for n, o in _states(obs).items()]


def table(obs):
    st = _states(obs); keys = sorted({k for o in st.values() for k in o.get("results") or {}})
    rows = ["| kernel | error | " + " | ".join(f"{n} ms" for n in st) + " |", "|---|---|" + "---|" * len(st)]
    for k in keys:
        r = [(o.get("results") or {}).get(k) or {} for o in st.values()]
        rows.append(f"| {k} | " + str(next((f"{x['err']:.1e}" for x in r if "err" in x), "fail")) + " | " + " | ".join(f"{x['ms']:.3f}" if "ms" in x else "-" for x in r) + " |")
    return "\n".join(rows)


def head_is_worse(base, head): return False, "report only"
