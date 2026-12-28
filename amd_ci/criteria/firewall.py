TITLE = "Studio watched-mode routing on Windows"
MODE = "differential"
NEEDS = ["windows"]

def gates(obs):
    return [(name, row.get("platform") == "win32" and row.get("checkpoint") == "connected",
             str(row)) for name, row in obs.items() if not name.startswith("_")]

def table(obs):
    return "\n".join(["| state | checkpoint | other |", "|---|---|---|"] + [
        f"| {key} | {row.get('checkpoint')} | {row.get('other')} |"
        for key, row in obs.items() if not key.startswith("_")])

def base_shows_defect(obs):
    return obs.get("other") == "connected"

def head_is_fixed(obs):
    return obs.get("other") == "refused"
