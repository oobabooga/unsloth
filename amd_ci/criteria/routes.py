TITLE = "One edit after a long terminal failure"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    out = []
    for arm in ("base", "head"):
        rows = obs[arm]["rows"]
        out.extend(
            [
                (arm + " cases", len(rows) == 4, "1 context, 4 pytest runs"),
                (
                    arm + " visibility",
                    all(
                        r["visible"]
                        == (
                            r["pos"] == "short"
                            or (r["pos"] != "unmarked" and arm == "head")
                        )
                        for r in rows
                    ),
                    "observed preview",
                ),
                (
                    arm + " GPU",
                    any("offloaded" in s for s in obs[arm]["gpu"]),
                    "llama-server",
                ),
            ]
        )
    return out


def table(obs):
    return str(
        {
            arm: [
                sum(
                    r["result"] == "correct" and r["pos"] == pos
                    for r in obs[arm]["rows"]
                )
                for pos in ("inbox", "billing", "refunds", "short")
            ]
            for arm in ("base", "head")
        }
    )


def head_is_worse(base, head):
    return False, "Diagnostic only"
