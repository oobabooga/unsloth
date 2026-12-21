TITLE = "HTML preview source selection, explicit archive tool"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    return [
        (
            a + " completed",
            len(obs[a]["rows"]) == 15
            and all(r["offloaded"] and r["prompt"] > 0 for r in obs[a]["rows"]),
            "three errors in five tool and context settings",
        )
        for a in ("base", "head")
    ]


def table(obs):
    return str({a: sum(r["ok"] for r in obs[a]["rows"]) for a in ("base", "head")})


def head_is_worse(base, head):
    return False, "diagnostic only"
