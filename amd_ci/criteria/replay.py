TITLE = "Visible answer replay at the context limit"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    checks = []
    for arm in ("base", "head"):
        rows = obs[arm]["rows"]
        checks.extend(
            [
                (arm + " complete", len(rows) == 12, "3 windows x 4 cases"),
                (arm + " offload", all(r["gpu"] for r in rows), "llama-server"),
                (
                    arm + " healthy",
                    all(
                        r["same"] and r["status"] == 200
                        for r in rows
                        if r["case"] == "control"
                    ),
                    "short input",
                ),
                (
                    arm + " at limit",
                    all(
                        r["before"] >= r["width"]
                        for r in rows
                        if r["case"] != "control"
                    ),
                    "full input",
                ),
            ]
        )
    return checks


def table(obs):
    return str(
        {arm: sum(r["closed"] for r in obs[arm]["rows"]) for arm in ("base", "head")}
    )


def head_is_worse(base, head):
    return False, "Diagnostic only"
