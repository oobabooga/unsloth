MODE = "differential"
TITLE = "Two successive LoRA adapters survive merged export"
NEEDS = ["rocm","gpu"]
def gates(obs):
    return [(s+" trained deltas on GPU",bool(o.get("on_device") and o.get("hip") and min(o["first"],o["second"])>0.05),str(o.get("gpu"))) for s,o in obs.items()]
def table(obs):
    return "|state|first|second|reload error|live unchanged|copies|\n|---|---|---|---|---|---|\n"+"\n".join("|"+s+"|"+"|".join(str(o.get(k)) for k in ("first","second","error","unchanged","live_copies"))+"|" for s,o in obs.items())
def base_shows_defect(base):
    return base["error"]>0.1
def head_is_fixed(head):
    return head["error"]<0.03 and head["unchanged"] and head["live_copies"]==[1]*6
