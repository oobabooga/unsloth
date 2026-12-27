TITLE='Desktop single-GPU DRM discovery on Linux gfx1151'
MODE='regression'
NEEDS=['gpu','rocm','discrete_gpu','multi_gpu','xpu','nvidia']
def gates(obs):
    rows=[]
    for k in ('base','head','merge'):
        if k=='merge' and k not in obs: continue
        v=obs.get(k,{})
        nodes=v.get('nodes',[])
        rows.append((k+' AMD DRM',len(nodes)==1 and nodes[0][1:] == ['amdgpu',True] and 'gfx1151' in v.get('arch','') and v.get('checksum')==2016,str(nodes)))
    rows.append(('baseline routes to AMD with hardware GL and not with software GL',obs.get('base',{}).get('plans')==['true','false'],str(obs.get('base',{}).get('plans'))))
    return rows
def head_is_worse(base,head):
    return head.get('plans')!=['Some(Amd)','None'], str(head.get('plans'))
def state_is_fixed(name,o):
    return o.get('plans')==['Some(Amd)','None'],str(o.get('plans'))
def table(obs):
    return '\n'.join(k+': '+str({q:v.get(q) for q in ('nodes','plans','arch','checksum','source')}) for k,v in obs.items() if not k.startswith('_'))
