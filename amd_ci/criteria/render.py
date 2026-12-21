TITLE = "Desktop log bursts and reduced motion CSS declarations"
MODE = "differential"
NEEDS = []
tail = [str(i) for i in range(103,603)]

def loggates(obs):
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

def logtable(obs):
    rows = ["| State | Frame log updates | Timer log updates | Startup updates | CSS durations |","|---|---|---|---|---|"]
    for name,o in obs.items():
        if name.startswith("_"): continue
        f,t = o.get("frame",{}),o.get("timer",{})
        rows.append(f"| {name} | {f.get('writes')} | {t.get('writes')} | {f.get('startup',{}).get('writes')} | {o.get('durations')} |")
    return "\n".join(rows)

def dialogs(o):
    return len(o['modes'])==2 and all(len(r['cycles'])==9 and all(c[1:]==[True,True,0] for c in r['cycles']) and not r['errors'] for r in o['modes'].values())
def gates(obs):
    return [(k+' hardware and 18 dialogs',dialogs(o) and o['compositor']=='enabled' and o['raster'].startswith('enabled'),o['renderer']) for k,o in obs.items() if not k.startswith('_')]
oldbase,oldhead=base_shows_defect,head_is_fixed
def base_shows_defect(o): return oldbase(o['logs'])
def head_is_fixed(o): return oldhead(o['logs'])
def table(obs):
    return logtable({k:o['logs'] for k,o in obs.items() if not k.startswith('_')})
