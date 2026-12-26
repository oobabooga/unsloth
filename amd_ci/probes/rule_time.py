"""Time of holds_an_answer: first call for a chat (index built), later calls without and with a match."""
import os,sys,time,statistics as st,random,json
sys.path.insert(0,os.environ["J_TREE"]+"/studio/backend"); HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(1,HERE)
import public_data as D
from storage import rag_db,studio_db
from core.rag import conversation_archive as A,store
C=time.perf_counter; r=random.Random(3); d=json.load(open(D._get("xiaowu0162/longmemeval-cleaned","longmemeval_s_cleaned.json"),encoding="utf-8")); PQ=set(D.PICK["B"]["longmemeval"]); d=[x for x in d if x["question_id"] not in PQ]
FIX=["What is the name of the hotel in Lisbon that I booked?","Where does the allotment key hang?","How many hours are in three days?","Can you help me to plan a trip to Japan with my family next summer, with good food and time for the museums?","Thanks a lot, that was very kind of you!","What is the capital of Norway?"]
def go(tid,br,q): s=C(); y=A.holds_an_answer(tid,q,[*br,dict(role="user",content=q)]); return y,(C()-s)*1000
f=lambda v: f"{len(v)} questions, median {st.median(v):.1f}, 95 % {sorted(v)[int(.95*(len(v)-1))]:.1f}, largest {max(v):.1f} ms" if v else "none"
print("LOAD",os.getloadavg(),os.cpu_count(),flush=True)
for want in(500,2000):
    T=[]
    for x in r.sample(d,60):
        for s in x["haystack_sessions"]:
            s=[t for t in s if (t["content"] or "").strip()]; T+=[dict(role=t["role"],content=t["content"]) for t in s]
        if len(T)>want*2: break
    tid=f"t{want}"; studio_db.upsert_chat_thread({"id":tid,"title":"t","modelType":"base","modelId":"m","createdAt":1}); T=T[:len(T)//2*2]; [studio_db.upsert_chat_message({"id":f"{tid}-{i}","threadId":tid,"role":m["role"],"content":[{"type":"text","text":m["content"]}],"createdAt":i+2,"parentId":f"{tid}-{i-1}" if i else None}) for i,m in enumerate(T)]; conn=rag_db.get_connection(); sc=store.conversation_archive_scope(tid); at=n=0; t0=time.time()
    while n<want and at<len(T): A.archive_turns(tid,T[at:at+200],branch=T[:at+200]); at+=200; n=conn.execute("SELECT count(*) c FROM chunks WHERE scope=?",(sc,)).fetchone()["c"]
    br=T[:at]
    rows=conn.execute("SELECT text FROM chunks WHERE scope=? ORDER BY rowid",(sc,)).fetchall(); print("BUILT",want,n,round(time.time()-t0),"s",flush=True); cold=[]
    for i in range(5): A._word_parts.clear(); cold.append(round(go(tid,br,FIX[1])[1],1))
    df={}
    for x in rows:
        for w in set(store.words(x["text"])): df[w]=df.get(w,0)+1
    yes,no=[],[]
    qs=FIX+["What about "+" ".join(r.sample(ws,min(len(ws),r.choice((3,4,6)))))+"?" for x in r.sample(rows,150) for ws in [sorted({w for w in store.words(x["text"]) if len(w)>3 and w not in store._ARCHIVE_STOPWORDS},key=df.get)[:r.choice((8,20,40))]]]
    for q in qs: v=[go(tid,br,q) for _ in range(3)]; (yes if v[0][0] else no).append(st.median(t for _,t in v))
    print("TIME",n,"parts, wall time | first call for the chat",cold,"ms | match:",f(yes),"| no match:",f(no),"| load",os.getloadavg()[0],flush=True)
