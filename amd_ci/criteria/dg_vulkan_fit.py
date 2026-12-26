"""Criteria: an oversized DiffusionGemma GGUF gets a partial split on a Vulkan GPU (unsloth#6528).

Defect: Studio returns no split, so every layer goes to a GPU that cannot hold them."""
TITLE = "DiffusionGemma: Auto split on a Vulkan GPU"
MODE = "differential"
NEEDS = ["gpu", "integrated_gpu", "discrete_gpu", "linux", "windows", "multi_gpu"]
GPUS = ("", "0")


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _runner(v):
    return v.get("runner") or {}


def _runner_ok(v):
    one, full = _runner(v).get("1") or {}, _runner(v).get("99") or {}
    return (all(x.get("rc") == 0 and x.get("committed") and x.get("vulkan_buffer") for x in (one, full))
            and str(one.get("offloaded")).startswith("offloaded 1/")
            and one.get("offloaded") != full.get("offloaded"))


def _fit(v, label):
    return [(v.get("fit") or {}).get(f"{label}/gpu={g!r}", "missing") for g in GPUS]


def gates(obs):
    st = _states(obs)
    seen = bool(st)
    return [
        ("Vulkan build and a real Vulkan device seen",
         seen and all(v.get("is_vulkan") and v.get("rows") for v in st.values()),
         ", ".join(f"{n}: {v.get('rows')}" for n, v in st.items())),
        ("runner used Vulkan with an empty CUDA mask and honoured NGL",
         seen and all(_runner_ok(v) for v in st.values()),
         ", ".join(f"{n}: {[(k, x.get('offloaded'), x.get('vulkan_buffer'), x.get('err')) for k, x in _runner(v).items()]}"
                   for n, v in st.items())),
        ("a model that fits keeps the default",
         seen and all(_fit(v, "small") == [None, None] for v in st.values()),
         ", ".join(f"{n}: {_fit(v, 'small')}" for n, v in st.items())),
    ]


def table(obs):
    rows = ["| state | fit | runner |", "|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('fit')} | {[(k, x.get('offloaded')) for k, x in _runner(v).items()]} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return _fit(base, "oversized") == [None, None]


def head_is_fixed(head):
    return all(isinstance(x, int) and 0 <= x < 30 for x in _fit(head, "oversized"))
