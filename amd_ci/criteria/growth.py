TITLE = "Automatic recall and coding tool precision"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    return [
        (
            a + " valid",
            len(obs[a]["rows"]) == 30
            and all(r["offloaded"] and r["prompt"] > 0 for r in obs[a]["rows"]),
            "3 windows, 5 retrieval cases, 5 tool decisions",
        )
        for a in ("base", "head")
    ]


def table(obs):
    return str({a: sum(r["ok"] for r in obs[a]["rows"]) for a in ("base", "head")})


def head_is_worse(base, head):
    return False, "diagnostic only"
