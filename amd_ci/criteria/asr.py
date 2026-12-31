import math
TITLE = 'Qwen3-ASR transcript supervision on tiny random audio model'
MODE = 'differential'
NEEDS = ['rocm','gpu','linux']
def gates(obs):
    for name,o in obs.items():
        if name.startswith('_'):
            continue
        yield name+' GPU training',bool(o.get('hip') and o.get('device','').startswith('cuda') and o.get('peak') and o.get('history') and math.isfinite(o['final']) and o.get('_probe_rc')==0),str(o.get('history'))
        yield name+' prompt and initial loss',o.get('prefix')==obs['base'].get('prefix') and abs(o.get('initial',100)-obs['base'].get('initial',0))<.01,str(o.get('initial'))
def base_shows_defect(o):
    return o['text']==o['prefix'].removesuffix('<|im_start|>assistant\n') and o['text']!=o['expected']
def head_is_fixed(o):
    return o['text']==o['expected'] and o['final']<o['initial']
def table(obs):
    return '\n'.join(f"{n}: transcript CE {o['initial']} to {o['final']}, graph breaks {o['breaks']}" for n,o in obs.items() if not n.startswith('_'))
