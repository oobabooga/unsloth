TITLE = "Linux gfx1151 inventory: failing binary and working control"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia", "windows", "multi_gpu"]

def ok(o):
    return (o.get("system") == "Linux" and o.get("control") is True and o.get("launches") == 4
            and o.get("absent") == [False]*3 and o.get("visible", {}).get("probe_failed") is True)

def gates(obs):
    return [("Linux inventory control",ok(obs["base"]),str(obs["base"].get("launches"))),
            ("merged state checked","merge" not in obs or ok(obs["merge"]),str(obs.get("merge", {}).get("launches")))]

def head_is_worse(base,head):
    return not ok(head), "Linux expects four launches and a working positive control"

def table(obs):
    return "|state|launches|absent|control|\n|---|---|---|---|\n"+"\n".join(
        f"|{k}|{v.get('launches')}|{v.get('absent')}|{v.get('control')}|" for k,v in obs.items() if not k.startswith("_"))
