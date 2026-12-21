TITLE = "Current notice among long search results"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    checks = []
    for arm in ("base", "head"):
        rows = obs[arm]["rows"]
        checks.append((arm + " complete", len(rows) == 12, "3 contexts, 4 notices"))
        checks.append(
            (
                arm + " GPU",
                any("offloaded" in s for s in obs[arm]["gpu"]),
                "llama-server",
            )
        )
        checks.append(
            (
                arm + " controls",
                all(r["visible"] for r in rows if r["case"] == "short"),
                "short notice",
            )
        )
    return checks


def table(obs):
    return str(
        {arm: sum(r["correct"] for r in obs[arm]["rows"]) for arm in ("base", "head")}
    )


def head_is_worse(base, head):
    return False, "Diagnostic only"
