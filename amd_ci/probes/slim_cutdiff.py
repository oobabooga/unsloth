"""cutdiff.py BACKEND OUT: told() over pages x questions x begins x rooms -> json"""
import sys,json,random,re,time; sys.path.insert(0,sys.argv[1]); sys.path.insert(1,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import compact_model_eval as C
from core.inference import cut_matches as M
src=open(__import__("os").path.dirname(__import__("os").path.abspath(__file__))+"/slim_calls.py").read(); ns={}; exec("import random\n"+src[src.index("URL ="):src.index("def main")],ns)
T=C.build_tasks(ns["fixture"]); out=[]; r=random.Random(1); t=time.process_time()
Q=[v[1] for v in T.values()]
for k,(pages,q,facts,_) in T.items():
    for u,body in list(pages.items())[:3]:
        if len(body)<2500: continue
        for q2 in (q, r.choice(Q), " and ".join(f[0] for f in facts)):
            for begin in (0,900,2500,9000):
                if begin>=len(body): continue
                for chars in (59,200,700,1990):
                    for pe in (None, lambda n: max(0,begin-n)):
                        out.append([k,begin,chars,bool(pe),M.told(body,begin,q2,chars,pe)])
json.dump(out,open(sys.argv[2],"w")); print(M.__file__,len(out),sum(bool(o[-1]) for o in out),round(time.process_time()-t,1),"s")
