MODE = "regression"
NEEDS = ["rocm"]

def gates(obs):
    return [(name, bool(o.get("checks")) and all(o["checks"].values()) and o.get("offload",False), str(o.get("checks")) + " GPU=" + str(o.get("offload"))) for name,o in obs.items()]

def head_is_worse(base,head):
    return not all(head["checks"].values()), "real file lookup and correction"

def table(obs):
    return "|state|model|windows|turns|\n|---|---|---|---|\n"+"\n".join(f"|{name}|{o.get('model')}|{o.get('windows')}|{o.get('turns')}|" for name,o in obs.items())
