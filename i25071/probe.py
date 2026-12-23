import subprocess,json,sys,os,hashlib,time
from concurrent.futures import ThreadPoolExecutor
os.makedirs('out',exist_ok=True)
ext='.exe' if os.name=='nt' else ''
KINDS=['lower','upper','digits','spaces','newlines','punct','cjk','marks','base64']
def run(a,*args,t=20):
    t0=time.time()
    try: p=subprocess.run([os.path.join('.','h_'+a+ext),*map(str,args)],capture_output=True,timeout=t)
    except subprocess.TimeoutExpired: return 'TIMEOUT','',t
    o=p.stdout.decode('utf-8','replace').strip().splitlines(); e=p.stderr.decode('utf-8','replace').strip().splitlines()
    msg=' '.join(o[-1:])
    if p.returncode==0: return 'ok',msg,time.time()-t0
    if p.returncode==3: return 'throws',msg+' | '+' '.join(x for x in e if 'Regex error' in x)[:160],0
    return 'crash rc=%d'%p.returncode,msg,0
names=subprocess.run([os.path.join('.','h_base'+ext),'list'],capture_output=True).stdout.decode().split('\n'); names=[n.strip() for n in names if n.strip()]
nnext=len(subprocess.run([os.path.join('.','h_nbase'+ext),'list'],capture_output=True).stdout.decode().split())
def smallest(i,k):
    lo,hi=0,None
    for n in [500,1000,2000,5000,10000,30000,100000,300000,1000000]:
        r=run('base','one',i,k,n)
        if r[0]=='TIMEOUT': return [names[i],k,'slow',n,'over 20 s']
        if r[0]!='ok': hi=n; bad=r; break
        lo=n
    if hi is None: return [names[i],k,'ok',1000000,r[1]]
    while hi-lo>max(1,hi//100):
        m=(lo+hi)//2; r=run('base','one',i,k,m)
        if r[0]=='ok': lo=m
        else: hi=m; bad=r
    return [names[i],k,bad[0],hi,bad[1]]
res={}
with ThreadPoolExecutor(3) as ex:
    res['base']=list(ex.map(lambda a:smallest(*a),[(i,k) for i in range(len(names)) for k in KINDS] if os.environ.get('SKIP_BASE')!='1' else []))
    print('== r14.2: smallest failing run'); 
    for r in res['base']:
        if r[2]!='ok': print('  %-60s %-9s %-14s n=%-8d %s'%(r[0][:60],r[1],r[2],r[3],r[4][:170]))
    for a,cnt in [('p808',len(names)),('head',len(names)),('nbase',nnext)]:
        j=[(i,k) for i in range(cnt) for k in KINDS]
        rr=list(ex.map(lambda x:(x,run(a,'one',*x,1000000 if a!='p808' or x[0] in (18,19) else 30000,t=60)),j)); res[a]=[[x[0],x[1],*r] for x,r in rr]
        bad=[r for r in res[a] if r[2]!='ok']; print('== %s: 1,000,000 long runs: %d ok, %d not ok, slowest %.1f s'%(a,len(rr)-len(bad),len(bad),max(r[4] for r in res[a])),[(names[b[0]] if a!='nbase' else b[0],b[1],b[2]) for b in bad][:200])
    print('== #808: tekken types', [(names[r[0]],r[1],r[2],r[3]) for r in res.get('p808',[]) if r[0] in (18,19)])
ref=json.load(open('splits_ref.json')); allok=True
for a in ['p808','head','nbase']:
    r=run(a,'splits','all','fuzz.bin','sp.txt',t=600); cur={}
    for l in open('sp.txt','rb'): cur.setdefault(l.split()[0].decode(),hashlib.sha256()).update(l.replace(b'\r\n',b'\n'))
    d=[k for k in ref[a] if cur[k].hexdigest()[:16]!=ref[a][k]]; print('== splits of %s against the Linux build: %d pre-tokenizers, different: %s  (%s)'%(a,len(ref[a]),d,r[1])); allok&=not d
for n in (1000,10000,100000,1000000): print('trigger', n, run('base','trigger',r'^[\s\S]*?(TOOL)[\s\S]*$',n)[:2], run('base','trigger','x*TOOL',n)[:2])
json.dump(res,open('out/probe.json','w'))
ok=allok and all(r[2]=='ok' for a in ('head','nbase') for r in res[a]); print('PROBE', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
