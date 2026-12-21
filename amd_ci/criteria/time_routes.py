TITLE = "Time to the next correct edit on a fresh server"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu"]


def gates(obs):
    rows = obs["head"]["rows"]
    return [
        (
            "base previews",
            obs["base"]["visible"] == [False, False, False, True],
            "from base checkout",
        ),
        (
            "model offload",
            any("offloaded" in x for x in obs["head"]["gpu"]),
            "llama-server",
        ),
        (
            "schedule",
            len(rows) == 44
            and all(
                r["arm"] == "AAAABBAABBA"[i // 4]
                and r["index"] == i // 4
                and r["ms"] > 0
                for i, r in enumerate(rows)
            ),
            "3 controls, 2 ABBA blocks",
        ),
        (
            "input retained",
            all(
                r["visible"]
                == (r["pos"] == "head" or r["arm"] == "B" and r["pos"] != "unmarked")
                for r in rows
            ),
            "preview",
        ),
    ]


def table(obs):
    return str(
        {
            arm: sum(
                r["result"] == "correct"
                for r in obs["head"]["rows"]
                if r["index"] >= 3 and r["arm"] == arm
            )
            for arm in "AB"
        }
    )


def head_is_worse(base, head):
    return False, "Diagnostic only"
