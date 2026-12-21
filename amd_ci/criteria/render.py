TITLE = "Glass visibility and dialog replay"
MODE = "differential"
NEEDS = []
def sizes(o):
    return o['modes']['liquid-3d+wallpaper']['polls']
def base_shows_defect(o):
    p=sizes(o)
    return p[0]>0 and p==[p[0]]*101
def head_is_fixed(o):
    p=sizes(o)
    return p[0]>0 and p==[p[0]]+[0,p[0]]*50
def gates(obs):
    rows=[]
    for k,o in obs.items():
        if k.startswith('_'): continue
        modes=o['modes']
        rows.append((k+' hardware',o['compositor']=='enabled' and o['raster'].startswith('enabled'),o['renderer']))
        rows.append((k+' wallpaper',modes['liquid-3d+wallpaper']['baked']>0,o['sha']))
        rows.append((k+' dialogs', len(modes)==3 and all(len(r['cycles'])==9 and all(c[1:]==[True,True,0] for c in r['cycles']) and not r['errors'] for r in modes.values()),str(list(modes))))
    return rows
def table(obs):
    return '\n'.join(f"{k} {o['sha']} polling before, hidden and restored {sizes(o)[:3]}" for k,o in obs.items() if not k.startswith('_'))
