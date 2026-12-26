TITLE = "INT4 scale recovery and adapter projection on ROCm"
MODE = "differential"
NEEDS = ["gpu", "rocm"]

def gates(obs):
    return [(name, bool(o.get("hip")) and o.get("_probe_rc") == 0 and
             len(o.get("rows", [])) == 12 and all(x["gpu"] for x in o["rows"]),
             str(o.get("gpu", o.get("_probe_rc"))))
            for name, o in obs.items() if not name.startswith("_")]

def base_shows_defect(base):
    return all(x["relative"] > .04 for x in base["rows"] if not x["lora"])

def head_is_fixed(head):
    if len(head["limits"]) != 5 or not all((x["matched"] if abs(x["change"]) == 1 else x["error"] < .035) and x["neighbors"] and abs(x["observed"]) > abs(x["limit"]) for x in head["limits"]):
        return False
    return all(x["used"] and x["dense_unchanged"] and x["kept"] > .90 and
               (.80 < x["share"] < 1.20 if x["lora"] else x["relative"] < .002)
               for x in head["rows"])
