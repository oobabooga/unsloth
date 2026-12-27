# SPDX-License-Identifier: AGPL-3.0-only
TITLE = "Compare a generated LoRA and its base with standalone scores"
NEEDS = ["gpu", "rocm"]
MODE = "differential"


def gates(obs):
    return [
        (
            name + " standalone ROCm",
            bool(o.get("hip") and o.get("peak") and o.get("single") == [1.0, 0.0]),
            str(o.get("single")),
        )
        for name, o in obs.items()
        if not name.startswith("_")
    ]


def base_shows_defect(o):
    return o["exit"] == 2 and o["missing"]


def head_is_fixed(o):
    return o["exit"] == 0 and o.get("pair") == o["single"] and o.get("delta") == 1.0


def table(obs):
    return "\n".join(
        [
            f"{n}: single {o.get('single')}, compare exit {o.get('exit')}, pair {o.get('pair')}, delta {o.get('delta')}, peak {o.get('peak')}"
            for n, o in obs.items()
            if not n.startswith("_")
        ]
    )
