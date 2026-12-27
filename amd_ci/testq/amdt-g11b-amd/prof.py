"""One training step split by part of the model and phase: kernel time, copies and idle time of the card. The labels come from marks on module forwards; backward kernels take the label of the forward op with the same autograd sequence number."""
import json,gzip,os,re,time,collections,bisect,statistics as st
import torch
from torch.profiler import profile,ProfilerActivity as PA,record_function
MARK="PART|"; ON=[False]
NAMES=[(r"\.ple_embedding$","n-gram table"),(r"\.ple$","n-gram layer (conv, projections, norms)"),(r"\.indexer$","attention: indexer"),(r"\.linear_attn$","attention: gated delta net"),(r"\.self_attn$","attention: full"),(r"\.mlp\.gate$","router"),(r"\.mlp\.shared_expert$","shared expert"),(r"\.mlp\.experts$","experts, other"),(r"\.mlp$","MoE block, other"),(r"hyper_connection(_mixer)?$","hyper connections"),(r"embed_tokens$","token embedding"),(r"lm_head$","output head")]
CLASSES={"NemoChonkLinearAttention":"attention: gated delta net","NemoChonkSparseAttention":"attention: full","NemoChonkIndexer":"attention: indexer","NemoChonkTopKRouter":"router","NemoChonkExperts":"experts, other","NemoChonkMoE":"MoE block, other","NemoChonkStreamRead":"residual streams","NemoChonkStreamConnection":"residual streams"}
def part(name,mod=None):
    if type(mod).__name__ in CLASSES: return CLASSES[type(mod).__name__]
    if name.endswith((".latent_down_proj",".latent_up_proj")): return "latent projections"
    if name.endswith(".mlp.shared_experts"): return "shared expert"
    if ".visual" in name: return None
    return next((v for k,v in NAMES if re.search(k,name)),None)
def marks_hooks(m):
    H=[]; S=[]
    for n,mod in m.named_modules():
        g=part(n,mod)
        if not g: continue
        def pre(_m,_a,g=g): r=record_function(MARK+g); r.__enter__(); S.append(r)
        def post(_m,_a,_o): S.pop().__exit__(None,None,None)
        H+=[mod.register_forward_pre_hook(pre),mod.register_forward_hook(post,always_call=True)]
    return lambda: [h.remove() for h in H]
def marks_forward(m):
    U=[]
    for n,mod in m.named_modules():
        g=part(n,mod)
        if not g: continue
        had="forward" in mod.__dict__; f=mod.forward
        def w(*a,_f=f,_g=g,**k):
            with record_function(MARK+_g): return _f(*a,**k)
        mod.forward=w; U.append((mod,had,f))
    return lambda: [mod.__dict__.__setitem__("forward",f) if had else mod.__dict__.pop("forward",None) for mod,had,f in U]
def trace(run,cpu,path,keep=None):
    with profile(activities=[PA.CUDA]+([PA.CPU] if cpu else [])) as p: info=run()
    p.export_chrome_trace(path); E=json.load(open(path))["traceEvents"]
    if keep:
        with open(path,"rb") as a,gzip.open(keep,"wb",3) as b: b.write(a.read())
    os.remove(path); return E,info
def union(I):
    out=[]
    for a,b in sorted(I):
        if out and a<=out[-1][1]: out[-1][1]=max(out[-1][1],b)
        else: out.append([a,b])
    return out
def overlap(a,b,U,S):
    i=max(0,bisect.bisect_right(S,a)-1); t=0.
    while i<len(U) and U[i][0]<b: t+=max(0.,min(b,U[i][1])-max(a,U[i][0])); i+=1
    return t
def gpu(E):
    K=sorted([(float(e["ts"]),float(e["dur"]),e["name"],e.get("args",{}).get("correlation"),e.get("args",{}).get("External id")) for e in E if e.get("ph")=="X" and e.get("cat")=="kernel"],key=lambda z:z[:2])
    C=sorted([(float(e["ts"]),float(e["dur"]),e["name"],e["args"].get("correlation"),e["args"].get("External id"),e["args"].get("bytes",0)) for e in E if e.get("ph")=="X" and e.get("cat")=="gpu_memcpy"],key=lambda z:z[:2]); return K,C
def split(E,wall):
    """Wall time of a light trace: kernels, idle while a copy between RAM and card runs, idle without any copy; and the idle before each kernel."""
    K,C=gpu(E); host=[c for c in C if "DtoD" not in c[2]]; onc=[(c[0],c[0]+c[1]) for c in C if "DtoD" in c[2]]; KU=union([(k[0],k[0]+k[1]) for k in K]+onc); CU=union([(c[0],c[0]+c[1]) for c in host]); CS=[u[0] for u in CU]; starts=[k[0] for k in K]
    gap=[(0.,0.)]*len(K); busy=sum(b-a for a,b in KU)/1e3; tw=tg=0.; big=[]
    for (a0,b0),(a1,b1) in zip(KU,KU[1:]):
        w=overlap(b0,a1,CU,CS); g=a1-b0-w; tw+=w; tg+=g; i=bisect.bisect_left(starts,a1)
        if i<len(K): gap[i]=(w,g)
        big.append((a1-b0,w,i))
    span=(KU[-1][1]-KU[0][0])/1e3
    way={}
    for d in ("HtoD","DtoH"):
        q=[c for c in host if d in c[2]]; way[d]=dict(ms=round(sum(c[1] for c in q)/1e3,1),GB=round(sum(c[5] for c in q)/1e9,3),n=len(q))
    return dict(wall=round(wall*1e3,1),span=round(span,1),kernels=round(busy,1),idle_while_copying=round(tw/1e3,1),idle_no_copy=round(tg/1e3,1),before_and_after=round(wall*1e3-span,1),n_kernels=len(K),copy_union=round(sum(b-a for a,b in CU)/1e3,1),**way),K,gap,sorted(big,reverse=True)[:12]
def labels(E):
    """correlation id -> (part, phase) of every launch, from the marks and ops around it on its thread."""
    T=collections.defaultdict(list)
    for e in E:
        if e.get("ph")=="X" and e.get("cat") in ("cpu_op","user_annotation","cuda_runtime","cuda_driver"): T[(e["pid"],e["tid"])].append((float(e["ts"]),-float(e.get("dur",0)),e["cat"],e["name"],e.get("args",{})))
    seen={}; info=collections.Counter(); R={}; X={}
    def lookup(tid,seq):   # newest forward op with this number: same thread (the replay) first
        for d in (0,-1,1,-2,2,-3,3):
            if (tid,seq+d) in seen: return seen[tid,seq+d]
        return seenany.get(seq)
    fs,ff={},collections.defaultdict(list)   # the profiler's own links from a forward op to its backward
    for e in E:
        if e.get("cat")=="fwdbwd":
            if e["ph"]=="s": fs[e["id"]]=(e["tid"],float(e["ts"]))
            elif e["ph"]=="f": ff[e["tid"]].append((float(e["ts"]),e["id"]))
    [v.sort() for v in ff.values()]; at={}
    for tid,L in T.items():   # part of every forward op, by its place
        S=[]
        for ts,nd,cat,name,_ in sorted(L,key=lambda z:(z[0],z[1])):
            end=ts-nd
            while S and S[-1][0]<=ts+1e-6 and not S[-1][0]>=end: S.pop()
            g=S[-1][1] if S else None
            if cat=="user_annotation" and name.startswith(MARK): g=name[len(MARK):].removesuffix("|b")
            elif cat=="user_annotation" and name.startswith("PHASE|"): g=None
            if cat=="cpu_op": at.setdefault((tid[1],ts),[]).append(g)
            S.append((end,g))
    def linked(tid,ts,end):
        v=ff.get(tid[1],[]); i=bisect.bisect_left(v,(ts-1e-6,-1))
        if i<len(v) and v[i][0]<=end and fs.get(v[i][1]) in at: return True,at[fs[v[i][1]]][-1]
        return False,None
    seenany={}; order=sorted(T,key=lambda k:(min((x[0] for x in T[k] if x[3].startswith("PHASE|")),default=float("inf"))))
    for tid in order:
        L=sorted(T[tid],key=lambda z:(z[0],z[1])); S=[]
        for ts,nd,cat,name,a in L:
            end=ts-nd
            while S and S[-1][0]<=ts+1e-6 and not S[-1][0]>=end: S.pop()
            up=S[-1] if S else (0,None,"none",None); g,ph=up[1],up[2]
            if cat=="user_annotation":
                if name.startswith("PHASE|"): ph=name[6:]; g=None
                elif name.startswith(MARK):
                    g=name[len(MARK):]
                    if g.endswith("|b"): g=g[:-2]; ph="backward"
                    elif ph=="backward": ph="recompute"
                S.append((end,g,ph))
            elif cat=="cpu_op":
                seq=a.get("Sequence number"); seq=int(seq) if seq is not None else None
                if name.startswith("autograd::engine::evaluate_function"):
                    ok,v=linked(tid,ts,end); w=lookup(tid,seq) if seq is not None else None; info["linked by the profiler"]+=ok; info["other part by number"]+=ok and v!=w; v=v if ok else w; info["backward nodes"]+=1; info[name[39:] if "heckpoint" in name else "ordinary nodes"]+=1; info["backward nodes without a part"]+=v is None; g,ph=(v,"backward")
                    if "CheckpointFunction" in name or "Checkpoint" in name: g="checkpoint (outside the parts)"
                elif seq is not None and seq>=0 and int(a.get("Fwd thread id",0) or 0)==0 and not name.startswith("autograd::") : seen[tid,seq]=g; seenany[seq]=g
                S.append((end,g,ph)); x=a.get("External id")
                if x is not None: X[x]=(g,ph)
            else:
                c=a.get("correlation")
                if c is not None and c not in R: R[c]=(g,ph) if S else None
                S.append((end,g,ph))
    return R,X,info
def label_of(k,R,X): v=R.get(k[3]); v=v if v is not None else X.get(k[4]); return (v[0] or "decoder layer / loss, not in a part",v[1]) if v else ("other thread","-")
def compiled(E,K):
    """Launches and kernel time from inside torch.compile's code, and the largest launchers outside of it; time of dtype and layout copies."""
    T=collections.defaultdict(list); dur={k[3]:k[1] for k in K}; nm={k[3]:k[2] for k in K}
    for e in E:
        if e.get("ph")=="X" and e.get("cat") in ("cpu_op","user_annotation","cuda_runtime","cuda_driver"): T[(e["pid"],e["tid"])].append((float(e["ts"]),-float(e.get("dur",0)),e["cat"],e["name"],e.get("args",{})))
    I=[0,0.]; O=[0,0.]; who=collections.defaultdict(lambda:[0,0.]); cast=[0,0.]; done=set()
    for L in T.values():
        S=[]
        for ts,nd,cat,name,a in sorted(L,key=lambda z:(z[0],z[1])):
            end=ts-nd
            while S and S[-1][0]<=ts+1e-6 and not S[-1][0]>=end: S.pop()
            up=S[-1] if S else (0,False,"",False)
            if cat in ("cuda_runtime","cuda_driver"):
                c=a.get("correlation")
                if c in dur and c not in done:
                    done.add(c); q=I if up[1] else O; q[0]+=1; q[1]+=dur[c]/1e3
                    if up[3]: cast[0]+=1; cast[1]+=dur[c]/1e3
                    if not up[1]: w=who[up[2][:60]+" | "+nm[c][:44]]; w[0]+=1; w[1]+=dur[c]/1e3
            else: S.append((end,up[1] or name.startswith(("Torch-Compiled Region","CompiledFunction","AOTDispatchCompiled")),name if cat=="cpu_op" and not name.startswith(MARK) else up[2],up[3] or name in ("aten::_to_copy","aten::copy_")))
    return dict(inside_launches=I[0],inside_ms=round(I[1],1),outside_launches=O[0],outside_ms=round(O[1],1),copy_op_launches=cast[0],copy_op_ms=round(cast[1],1)),sorted(((round(v[1],2),v[0],k) for k,v in who.items()),reverse=True)[:14],sorted(((v[0],round(v[1],2),k) for k,v in who.items()),reverse=True)[:8]
def align(A,B,look=300):
    """Index in B of every kernel of A with the same name in the same order (small insertions are skipped)."""
    out=[None]*len(A); i=j=0
    while i<len(A) and j<len(B):
        if A[i]==B[j]: out[i]=j; i+=1; j+=1; continue
        for d in range(1,look):
            if A[i:i+4]==B[j+d:j+d+4]: j+=d; break
            if A[i+d:i+d+4]==B[j:j+4]: i+=d; break
        else: i+=1; j+=1
    return out
def run(m,step,out,tag="QPROF",tmp="trace.json",card=True):
    """step() does one whole step and marks its phases with record_function("PHASE|...")."""
    def timed():
        t=time.time(); step(); torch.cuda.synchronize() if card else None; return time.time()-t
    if not card:   # check of the labels alone: launches do not exist here, so ops are counted
        for how,marks in (("hooks",marks_hooks),("forward",marks_forward)):
            ON[0]=True; off=marks(m)
            try:
                with profile(activities=[PA.CPU]) as p: step()
            finally: off(); ON[0]=False
            p.export_chrome_trace(tmp); E=json.load(open(tmp))["traceEvents"]; os.remove(tmp); R,X,info=labels(E); print(tag,"CPU LABELS",how,dict(info),sorted(((k,n) for k,n in collections.Counter(X.values()).items()),key=lambda z:-z[1]),flush=True)
        return
    timed(); LI=[]
    for z in range(3): E,w=trace(timed,False,tmp,None); LI.append(split(E,w)); del E
    LI.sort(key=lambda z:z[0]["wall"]); [print(tag,"WALL",json.dumps(z[0]),flush=True) for z in LI]; base,K0,gap,big=LI[1]; best=None
    for how,marks in (("hooks",marks_hooks),("forward",marks_forward)):
        ON[0]=True; off=marks(m)
        try: timed(); E,w=trace(timed,True,tmp,out+f"/trace_{tag}.json.gz" if "P2048" in tag else None)
        finally: off(); ON[0]=False
        K,C=gpu(E); a=collections.Counter(k[2] for k in K0); b=collections.Counter(k[2] for k in K); diff=sum((a-b).values())+sum((b-a).values()); al=align([k[2] for k in K0],[k[2] for k in K]); hit=sum(x is not None for x in al)/max(1,len(al))
        print(tag,"MARKS",how,"kernels",len(K),"unmarked",len(K0),"different %.2f%%"%(100*diff/max(1,len(K0))),"aligned %.2f%%"%(100*hit),"marked step %.0f ms"%(w*1e3),flush=True)
        if best is None or diff<best[0]: best=(diff,E,K,C,al,how)
        if diff<=.01*len(K0): break
    diff,E,K,C,al,how=best; R,X,info=labels(E); lab=[label_of(k,R,X) for k in K]; print(tag,"LABELS from",how,dict(info),flush=True)
    G=collections.defaultdict(lambda:[0.,0.,0.,0]); names=collections.defaultdict(collections.Counter)
    for k,l in zip(K,lab): G[l][0]+=k[1]/1e3; G[l][3]+=1; names[l][k[2][:48]]+=k[1]/1e3
    for i,j in enumerate(al):
        l=lab[j] if j is not None else ("not aligned","-"); G[l][1]+=gap[i][0]/1e3; G[l][2]+=gap[i][1]/1e3
    d,o,n=compiled(E,K); print(tag,"COMPILED",json.dumps(d),flush=True); print(tag,"OUTSIDE by ms",o,flush=True); print(tag,"OUTSIDE by launches",n,flush=True)
    kn=collections.defaultdict(lambda:[0,0.])
    for k in K0: kn[k[2][:70]][0]+=1; kn[k[2][:70]][1]+=k[1]/1e3
    print(tag,"KERNELS",[(round(v[1],2),v[0],k) for k,v in sorted(kn.items(),key=lambda z:-z[1][1])[:14]],flush=True)
    print(tag,"TABLE part | phase | kernels ms | wait with a copy running ms | launch gap ms | launches | largest kernels",flush=True)
    for l,v in sorted(G.items(),key=lambda z:-sum(z[1][:3])): print(tag,"ROW %s | %s | %.1f | %.1f | %.1f | %d |"%(*l,*v),[(n,round(x,1)) for n,x in names[l].most_common(3)],flush=True)
    CG=collections.defaultdict(lambda:[0.,0,0])
    for c in C: d=next((z for z in ("HtoD","DtoH","DtoD") if z in c[2]),c[2]); l=(d,)+label_of(c,R,X); CG[l][0]+=c[1]/1e3; CG[l][1]+=int(c[5] or 0); CG[l][2]+=1
    for l,v in sorted(CG.items(),key=lambda z:-z[1][0])[:18]: print(tag,"COPY %s | %s | %s | %.1f ms | %.3f GB | %d"%(*l,v[0],v[1]/1e9,v[2]),flush=True)
    print(tag,"LONGEST IDLE",[(round(t/1e3,2),"copy %.2f"%(w/1e3),lab[al[i]] if i<len(al) and al[i] is not None else None) for t,w,i in big],flush=True)
    P=collections.Counter()
    for l,v in G.items(): P["kernels: %s, %s"%l]+=v[0]
    P["waiting for copies between RAM and card"]+=base["idle_while_copying"]; P["launch gaps (card idle, no copy)"]+=base["idle_no_copy"]
    print(tag,"TOP",[(k,round(v,1)) for k,v in P.most_common(8)],"of a step of",base["wall"],"ms",flush=True)
