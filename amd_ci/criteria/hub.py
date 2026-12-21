TITLE="Hub Retry detachment"
MODE="differential"
NEEDS=[]
def base_shows_defect(o):
    return o['alive']>=10
def head_is_fixed(o):
    return o['alive']<=2
def gates(obs):
    rows=[]
    for k,o in obs.items():
        if k.startswith('_'):continue
        rows.append((k+' hardware',o['compositor']=='enabled' and o['raster'].startswith('enabled'),o['renderer']))
        rows.append((k+' requests',o['requests']>=13 and not o['errors'],str(o['requests'])))
    return rows
def table(obs):
    return '\n'.join(f"{k} {o['sha']} still reachable {o['alive']}/12" for k,o in obs.items() if not k.startswith('_'))
