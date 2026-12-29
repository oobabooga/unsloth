TITLE = "Strata local reload"
MODE = "differential"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    return [(name, o.get("manual")=="catalog", str(o)) for name,o in obs.items() if not name.startswith("_")]
def table(obs):
    return str(obs)
def base_shows_defect(o):
    return o["reload"] == o["removed"] == "catalog"
def head_is_fixed(o):
    return o["reload"] == o["incomplete_first"] == "local" and o["removed"] == "refused"
