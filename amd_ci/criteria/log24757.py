TITLE = "Desktop log bursts and reduced motion CSS declarations"
MODE = "differential"
NEEDS = []
tail = [str(i) for i in range(103,603)]

def gates(obs):
    return [(f"{name} executed both dispatch modes", all(o.get(m,{}).get("writes",0)>0 for m in ("frame","timer")), o.get("node","missing")) for name,o in obs.items() if not name.startswith("_")]

def correct(r, writes, startup):
    return (r["lines"] == tail and r["writes"] == writes and r["pending"] == 0
            and r["startup"] == {"value":"desktopStartup.nearlyDone","writes":startup}
            and r["afterReset"] == ["after reset"])

def base_shows_defect(o):
    return o["durations"] == ["0s","0.01ms"]*2 and all(correct(o[m],603,201) for m in ("frame","timer"))

def head_is_fixed(o):
    return o["durations"] == ["initial","0.01ms"]*2 and all(
        correct(r,1,1) and r["queued"]==tail and r["frames"]==1 and r["timers"]==[100]
        for r in (o["frame"],o["timer"]))

def table(obs):
    rows = ["| State | Frame log updates | Timer log updates | Startup updates | CSS durations |","|---|---|---|---|---|"]
    for name,o in obs.items():
        if name.startswith("_"): continue
        f,t = o.get("frame",{}),o.get("timer",{})
        rows.append(f"| {name} | {f.get('writes')} | {t.get('writes')} | {f.get('startup',{}).get('writes')} | {o.get('durations')} |")
    return "\n".join(rows)
