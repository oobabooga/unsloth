"""PR 24183, extra command-generation tests. Run with cwd at each source snapshot."""
import os,sys,platform,json,collections
from pathlib import Path
sys.path.insert(0,os.path.abspath('studio/backend/tests'))
import _launch_plan_harness as h
out=Path(sys.argv[1]).absolute()
out.mkdir(exist_ok=True)
models=out/'models'
h.materialize(str(models))
q='qwen4_35b_a3b_q4kxl'
iq='qwen4_35b_a3b_iq3xxs'
dense='qwen38_27b_q4kxl'
g='gemma4_26b_a4b_q4kxl'
amd='AMD Radeon RX 7900 GRE'
generic='AMD Radeon(TM) Graphics'
apu='AMD Radeon 780M Graphics'
cells=[]
def add(osname='win',vendor='rocm',m=q,t=49069,a=35205,tag='auto',card=amd,v=16,free=16219,ev=None,extra=None,commit=None,remove=None):
    if vendor=='cpu': v=0
    label= '-'.join([vendor,osname])
    cid=f'{label}|{m}|{t}|{a}|{tag}'
    assert not any(c['id']==cid for c in cells),cid
    profile=dict(cpus=32,phys=16,card=card,free_mib=free,env=ev or {}) | (extra or {})
    cells.append(dict(id=cid,group=label,model=m,ram_gb=t/1024,vram_gb=v,gen=4,profile=tag,
                      pf=profile,avail=a,commit=commit,remove=remove))
for tag,ev in [('default',{}),('off',{'UNSLOTH_ROCM_MOE_PIN':'off'})]:
    add(tag='issue_'+tag,ev=ev)
    add(a=40960,tag='roomy_'+tag,ev=ev)
    add(v=24,free=23800,card='AMD Radeon RX 7900 XTX',t=40960,a=32768,tag='fallback_'+tag,ev=ev)
    add(t=32768,a=28160,tag=tag+'_cram0',ev=ev)
orig=h._run_cell
fake=h.fake_gpu
def run(cell,models_dir,out,torch,psutil,HM,L,CQ,NV,RI,LoadRequest,ModelConfig,B):
    h.PROFILES[cell['profile']]=cell['pf']
    h._ram_avail_gb=lambda t:cell['avail']/1024
    vendor,osname=cell['group'].split('-')
    def gpu(c):
        vendor,spec,t,f=fake(c)
        if vendor=='rocm' and c['vram_gb']==16:
            t=16368
            spec=spec.replace('|16304|','|16368|')
        return vendor,spec,t,f
    h.fake_gpu=gpu
    import utils.llama_cpp_freshness as fresh
    if not cell['profile'].startswith('gold'):
        fresh.read_install_marker=lambda *a,**kw: dict(binary_repo='unslothai/llama.cpp',binary_release_tag='b13171-mix-b01aa90',backend='rocm')
    def request(**kw):
        tag=cell['profile']
        if '_cram' in tag and not tag.endswith('None'):kw['cache_ram']=int(tag.split('_cram')[1])
        return LoadRequest(**kw)
    row=orig(cell,models_dir,out,torch,psutil,HM,L,CQ,NV,RI,request,ModelConfig,B)
    return row
h._run_cell=run
os.environ['LAUNCH_PLAN_LOG_LEVEL']='WARNING'
name='rocm-win'
wd=out/name
wd.mkdir(exist_ok=True)
res=h.run_group(name,cells,str(models),str(wd),2)
clean={}
for cid,row in res.items():
    argv=row.get('argv') or []
    if not argv: raise RuntimeError(str(row.get('error'))[:450])
    clean[cid.split('|')[-1]]=[h.flag(argv,f) for f in ['--load-mode','--moe-cache-mib','--cache-ram','--lazy-mode','-c','--parallel']]
if len(clean)!=len(cells): raise RuntimeError('incomplete launch plans')
(out/'plans.json').write_text(json.dumps(clean,indent=1))

