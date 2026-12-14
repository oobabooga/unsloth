TITLE = "Diagnostic: nested native stderr capture under Windows PowerShell 5.1"
MODE = "differential"
NEEDS = ["windows"]
DIAGNOSTIC = True


def gates(obs):
    return [("probe ran", all(not v.get("error") for n, v in obs.items() if not n.startswith("_")), "")]


def table(obs):
    rows = []
    for n, v in obs.items():
        if n.startswith("_"):
            continue
        for k, r in v.items():
            if isinstance(r, dict):
                rows.append(f"### {n} {k}\n```\n{r}\n```")
    return "\n".join(rows)


def base_shows_defect(base):
    return True


def head_is_fixed(head):
    return True
