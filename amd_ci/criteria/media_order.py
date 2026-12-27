TITLE = "Remote image batch handoff"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "linux", "mlx", "nvidia"]
IDS = ["0", "1", "2", "3"]


def gates(obs):
    return [
        (name, bool(v.get("hip")) and v.get("running") == IDS and v.get("closed") is True
         and v.get("pixels") == [[True, i, i] for i in range(4)], str(v))
        for name, v in obs.items() if not name.startswith("_")
    ]


def base_shows_defect(base):
    return base.get("saved") == []


def head_is_fixed(head):
    return head.get("saved") == IDS


def table(obs):
    return "\n".join(f"{name}: {v}" for name, v in obs.items() if not name.startswith("_"))
