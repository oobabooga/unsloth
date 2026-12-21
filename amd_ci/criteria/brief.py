TITLE = "Managed task selection and edit precision"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    return [
        (
            a + " valid",
            len(obs[a]["rows"]) == 24
            and all(r["offloaded"] and r["prompt"] > 0 for r in obs[a]["rows"]),
            "2 windows, 12 tool decisions",
        )
        for a in ("base", "head")
    ]


def table(obs):
    return str({a: sum(r["ok"] for r in obs[a]["rows"]) for a in ("base", "head")})


def head_is_worse(base, head):
    return False, "diagnostic only"
