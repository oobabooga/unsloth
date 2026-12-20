"""Small, stratified multi-hop evidence retention test. No inference or network."""
import hashlib
import json
import sys
from pathlib import Path
import pyarrow.parquet as pq

ws = Path.cwd()
backend = (ws / sys.argv[1] / "studio/backend").resolve()
sys.path.insert(0, str(backend))
from core.inference import checkpoint
assert backend in Path(checkpoint.__file__).resolve().parents
out = ws / "outputs/final24626"
data = pq.ParquetFile(next((ws/"temp/hotpot24626/distractor").glob("*.parquet")))
rows = sum((b.to_pylist() for b in data.iter_batches(512)), [])
assert len(rows) == 7405
def valid(row):
    c = row["context"]
    texts = dict(zip(c["title"],c["sentences"]))
    sf = row["supporting_facts"]
    return len(set(sf["title"]))>=2 and all(0<=i<len(texts.get(t,())) for t,i in zip(sf["title"],sf["sent_id"]))
rows = list(filter(valid,rows))
print("Eligible rows",len(rows))
def rank(row):
    return hashlib.sha256(("3407-" + row["id"]).encode()).digest()
examples = [row for kind in ("bridge","comparison")
            for row in sorted((r for r in rows if r["type"] == kind),key=rank)[:120]]
def price(m):
    return (len(json.dumps(m,ensure_ascii=False,separators=(",",":")))+3)//4
def say(role,content):
    return dict(role=role,content=content)
def exchange(name,i,arg,result):
    fn=dict(name=name,arguments=json.dumps(arg))
    return [dict(role="assistant",content="",tool_calls=[dict(type="function",id=i,function=fn)]),
            dict(role="tool",name=name,tool_call_id=i,content=result)]
def evidence(row):
    c = row["context"]
    texts = dict(zip(c["title"],c["sentences"]))
    sf = row["supporting_facts"]
    return [title+": "+texts[title][i].strip() for title,i in zip(sf["title"],sf["sent_id"])]
def run(row,index,width):
    refs = evidence(row)
    question = row["question"]
    history = [say("system","Answer only from the verified record. Other cases in the audit log are unrelated."),
               say("user","Find the sources needed for this question. "+question),
               *exchange("web_search","lookup",dict(query=question),"\n".join(refs)),
               say("assistant","Source check complete. I will use the verified record when the audit is complete.")]
    opts = dict(can_reset=True,keeps_boundary=True,sticky_dropped=0,context_length=width,
                max_tokens=None,count_tokens=lambda ms:sum(map(price,ms)),estimate_message=price)
    if sys.argv[2]=="after":
        opts["retain_tool_receipts"]=True
    resets = 0
    for turn in range(6):
        audit = []
        while sum(len(s) for s in audit) < 4100:
            other = rows[(index*31+turn*103+len(audit)*7)%len(rows)]
            if other["id"]==row["id"]:
                audit.append("Current case excluded.")
                continue
            audit.append("Case "+other["id"]+"\n"+"\n".join(evidence(other)))
        history.extend([say("user",f"Check audit file {turn+1} for duplicate cases."),
                        *exchange("terminal",f"log{turn}",dict(command=f"cat audit-{turn+1}.txt"),"\n".join(audit)),
                        say("assistant",f"Checked batch {turn+1}. No change to the verified record.")])
        if turn==5:
            history.append(say("user","Return only the short answer, with no explanation. If evidence is missing, return UNKNOWN. "+question))
        fitted,info=checkpoint.fit_checkpoint_context(history,checkpoint_source=history,**opts)
        if info and info["checkpoint_started"]:
            resets+=1
            opts.update(sticky_dropped=info["dropped_messages"],sticky_exchanges=info.get("boundary_exchanges",0))
    assert info and info["fits"] and resets
    body="\n".join(m.get("content","") for m in fitted if m.get("role")=="tool" and m.get("tool_call_id")=="lookup")
    hit=sum(s in body for s in refs)
    obs=dict(id=row["id"],width=width,kind=row["type"],arm=sys.argv[2],resets=resets,
             references=len(refs),retained=hit,all=int(hit==len(refs)),tokens=sum(map(price,fitted)))
    return obs,fitted

stats=[]; live=[]
for index,row in enumerate(examples):
    width=(2048,4096,8192)[index%3]
    obs,ms=run(row,index,width)
    stats.append(obs)
    if index%120<12:
        live.append(dict(id=f"{row['id']}-{width}-{sys.argv[2]}",messages=ms,expected=row["answer"]))
for w in (2048,4096,8192):
    group=[x for x in stats if x["width"]==w]
    print(w,len(group),{k:sum(x[k] for x in group) for k in ("references","retained","all","tokens","resets")})
(out/f"hotpot-{sys.argv[2]}.json").write_text(json.dumps(stats))
(ws/f"temp/hops-{sys.argv[2]}.json").write_text(json.dumps(live))
