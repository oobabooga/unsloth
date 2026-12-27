TITLE = "Real Windows PnP inventory with a failing CLI; Linux control"
MODE = "differential"
NEEDS = ["windows", "gpu", "rocm", "nvidia", "multi_gpu"]

def gates(obs):
    return [(name + " used Windows and retained the control", o.get("system") == "Windows" and o.get("control") is True, str(o.get("system"))) for name, o in obs.items() if not name.startswith("_")]

def base_shows_defect(o):
    return o["launches"] == 4 and o["absent"] == [False]*3 and o["errors"] == ["nvidia-smi did not answer"]*3 and o["visible"].get("probe_failed") is True

def head_is_fixed(o):
    return o["launches"] == 0 and o["absent"] == [True]*3 and o["visible"].get("smi_absent") is True

def table(obs):
    rows = ["|state|OS|launches|absent|visible|", "|---|---|---|---|---|"]
    for k,o in obs.items():
        if not k.startswith("_"):
            rows.append(f"|{k}|{o.get('system')}|{o.get('launches')}|{o.get('absent')}|{o.get('visible')}|")
    return "\n".join(rows)
