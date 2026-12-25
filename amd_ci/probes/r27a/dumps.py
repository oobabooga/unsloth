# what the key was made of, load by load; every difference to the first load of the same side
import pickle,glob,sys,collections
G=collections.defaultdict(list); one=lambda u:u if isinstance(u,bytes) else u[0]
def show(u): return repr(u[:90]) if isinstance(u,bytes) else f"code/long {u[0]} {len(u[1])} bytes"
for f in sorted(glob.glob(sys.argv[1]+'/dump_*'),key=lambda f:(f.rsplit('/',1)[1].split('.')[0],int(f.split('.')[-2]))):
    fp,out,th,mods,seqs=pickle.load(open(f,'rb')); n=f.rsplit('/',1)[1]
    if fp is None: print(n,'no key'); continue
    print(n,fp['pipe'][-22:],'pipe',fp['pipe_code'][:6],*[('encoder',e['code'][:6],'modules',e['modules'][:6],'config',e['config'][:4],'weights',e['weights'][:4]) for e in fp['encoders'].values()],'env',fp['env'],'functions',len(out),'modules',len(mods)); G[n.split('_')[1],fp['pipe']].append((n,out,seqs,fp))
for p,L in G.items():
    a=L[0]
    for b in L[1:]:
        if len(a[2])!=len(b[2]): print(p,b[0],'other number of digests',len(a[2]),len(b[2]))
        for q,(x,y) in enumerate(zip(a[2],b[2])):
            X=[one(u) for u in x]; Y=[one(u) for u in y]
            if X==Y: continue
            import difflib
            m=[o for o in difflib.SequenceMatcher(None,X,Y,autojunk=False).get_opcodes() if o[0]!='equal']; print(p[0],a[0],'->',b[0],'digest',q,'steps',len(X),len(Y),'places that differ',len(m))
            for t,i1,i2,j1,j2 in m[:8]:
                print('    ',t,'after',[show(u) for u in x[max(0,i1-2):i1]],'WAS',[show(u) for u in x[i1:i2]][:4],'NOW',[show(u) for u in y[j1:j2]][:4])
                for u,v in zip(x[i1:i2],y[j1:j2]):
                    if not isinstance(u,bytes) and not isinstance(v,bytes):
                        r,s=u[1],v[1]; d=[i for i in range(min(len(r),len(s))) if r[i]!=s[i]]; print('        lengths',len(r),len(s),'bytes that differ',len(d),[(i,hex(r[i]),hex(s[i]),s[i:i+24]) for i in d[:3]]); break
