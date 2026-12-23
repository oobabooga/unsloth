# models.py NAME=EXE ...: real binaries, vocabularies of published models, long runs of one kind of character
import subprocess,sys,json,re,time,os
from concurrent.futures import ThreadPoolExecutor
from mkvocab import make
exes=[a.split('=',1) for a in sys.argv[1:]]; os.makedirs('out',exist_ok=True)
def ids(exe,v,f,t=90):
    try: p=subprocess.run([exe,'-m',v,'-f',f,'--ids','--no-bos','--no-escape','--log-disable'],capture_output=True,timeout=t)
    except subprocess.TimeoutExpired: return 'over %d s'%t,None
    m=re.search(r'\[([\d, ]*)\]\s*$',p.stdout.decode('utf-8','replace').strip())
    e=[l for l in p.stderr.decode('utf-8','replace').splitlines() if 'Regex error' in l or 'error loading' in l or 'unknown pre' in l]
    return ('exit %d %s'%(p.returncode,' '.join(e)[:110])),([int(x) for x in m[1].split(',') if x.strip()] if m else None)
U={'letters':'a','digits':'7','spaces':' ','newlines':'\n','dashes':'-','cjk':'\u4e2d'}
def sweep(a):
    name,exe,v,tag,k=a
    def go(n):
        f='t_%s_%s_%s.txt'%(name,tag,k); open(f,'w',encoding='utf-8',newline='').write('x '+U[k]*n+' y'); return ids(exe,v,f)
    lo,hi,bad=0,None,None
    for n in (100,300,1000,3000,10000,30000,100000):
        r=go(n)
        if r[1] is None: hi=n; bad=r; break
        lo=n
    if hi is None: return k,'ok'
    if lo==0 and hi==100: return k,'fails at 100: '+bad[0]
    while hi-lo>max(1,hi//50):
        m=(lo+hi)//2; r=go(m)
        if r[1] is None: hi=m; bad=r
        else: lo=m
    return k,'FAILS from %d (%s)'%(hi,bad[0])
res={}
for pre,model,url in json.load(open('models.json')):
    v='v_%s.gguf'%re.sub(r'\W','_',model)
    try: p=make(url,v)
    except Exception as e: print(model,'vocab:',repr(e)[:100]); continue
    for name,exe in exes:
        with ThreadPoolExecutor(4) as ex: r=dict(ex.map(sweep,[(name,exe,v,re.sub(r'\W','_',model),k) for k in U]))
        res[name+'|'+model]=r; good=all(x=='ok' for x in r.values())
        print('%-18s %-14s %-40s %s'%(name,p,model,'all ok up to 100000' if good else r),flush=True)
    if model.startswith('NemoChonk'):
        ref=json.load(open('mixed_ref.json')); import hashlib
        for name,exe in exes:
            t0=time.time(); r=ids(exe,v,'mixed.txt',600)
            print(name,'mixed text 3.4 MB:',r[0] if r[1] is None else '%d ids, equal to tiktoken with tekken.json: %s, %.1f s'%(len(r[1]),hashlib.sha256(','.join(map(str,r[1])).encode()).hexdigest()==ref['sha'],time.time()-t0),flush=True)
    if os.environ.get('KEEP')!='1': os.remove(v)
json.dump(res,open('out/models.json','w'),indent=1)
