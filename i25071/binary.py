# real llama-tokenize binaries with the real vocabulary: binary.py NAME PATH
import subprocess,sys,json,hashlib,re,time,os
name,exe=sys.argv[1:3]; vocab=sys.argv[3]
def tok(f,t=300):
    t0=time.time()
    try: p=subprocess.run([exe,'-m',vocab,'-f',f,'--ids','--no-bos','--no-escape','--log-disable'],capture_output=True,timeout=t)
    except subprocess.TimeoutExpired: return 'TIMEOUT',None,t,''
    o=p.stdout.decode('utf-8','replace'); m=re.search(r'\[([\d, ]*)\]\s*$',o.strip())
    err=[l for l in (p.stderr.decode('utf-8','replace')+o[:0]).splitlines() if 'regex' in l.lower() or 'what()' in l]
    return p.returncode,[int(x) for x in m[1].split(',') if x.strip()] if m else None,time.time()-t0,' | '.join(err)[-300:]
def make(k,n):
    u={'letters':'a','digits':'7','spaces':' ','newlines':'\n','dashes':'-','cjk':'\u4e2d'}[k]
    open('t.txt','w',encoding='utf-8',newline='').write('x '+u*n+' y')
r0=tok('small.txt') if os.path.exists('small.txt') else None
for k in ['letters','digits','spaces','newlines','dashes','cjk']:
    lo,hi,bad=0,None,None
    for n in [300,1000,3000,10000,30000,100000,400000,1000000]:
        make(k,n); r=tok('t.txt',60)
        if r[1] is None: hi=n; bad=r; break
        lo=n
    if hi is None: print('%s %-9s ok up to %d characters, %.1f s'%(name,k,lo,r[2])); continue
    while hi-lo>max(1,hi//100):
        m=(lo+hi)//2; make(k,m); r=tok('t.txt',60)
        if r[1] is None: hi=m; bad=r
        else: lo=m
    print('%s %-9s FAILS from %d characters: exit %s %s'%(name,k,hi,bad[0],bad[3]))
ref=json.load(open('mixed_ref.json')); r=tok('mixed.txt')
if r[1] is None: print(name,'mixed text: no ids, exit',r[0],r[3])
else: print(name,'mixed text: %d ids, reference %d (tiktoken with tekken.json), equal: %s, %.1f s'%(len(r[1]),ref['n'],hashlib.sha256(','.join(map(str,r[1])).encode()).hexdigest()==ref['sha'],r[2])); json.dump(r[1],open('out/ids_%s.json'%name,'w'))
