"""Does Studio's own code carry on a half-written call in every template's format?  Real llama-server, the checkout's open_call and render helpers."""
import argparse,glob,json,os,subprocess,sys,time,urllib.request
ap=argparse.ArgumentParser(); ap.add_argument("--models",required=True); ap.add_argument("--server",required=True); ap.add_argument("--tools",default="tool_word_sets.json"); ap.add_argument("--out",default="formats.jsonl"); ap.add_argument("--ngl",default="99"); a=ap.parse_args(); T0=time.time()
sys.path.insert(0,os.environ["STUDIO_BACKEND"])
import core.inference.llama_cpp as L
from core.inference.cut_calls import open_call,is_whole
print("TREE",L.__file__,flush=True)
HERE=os.path.dirname(os.path.abspath(__file__)); src=open(os.path.join(HERE,"continue_formats.py")).read(); ns={}; exec(src[src.index('MARK, TEXT'):src.index("rows, f = ")],ns); CASES,MARK=ns["CASES"],ns["MARK"]
TOOLS=[t for t in json.load(open(os.path.join(HERE,a.tools)))["at4k"] if t["function"]["name"] in("edit_file","python","terminal")]; f=open(a.out,"w"); rows=[]
from huggingface_hub import hf_hub_download
for n,spec in enumerate(a.models.split(",")):
    repo,file=spec.split(":"); port=18490+n
    try: model=hf_hub_download(repo,file)
    except Exception as e: print(repo,"download",type(e).__name__,flush=True); continue
    srv=subprocess.Popen([a.server,"-m",model,"--port",str(port),"--host","127.0.0.1","-np","1","-c","8192","-ngl",a.ngl,"--jinja","--no-webui","--no-warmup"],stdout=open("server.log","w"),stderr=subprocess.STDOUT,env=dict(os.environ,LD_LIBRARY_PATH=os.path.dirname(a.server)+":"+os.environ.get("LD_LIBRARY_PATH","")))
    try:
        for _ in range(300):
            if srv.poll() is not None: print(repo,"server died",open("server.log").read()[-800:],flush=True); break
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=3); break
            except Exception: time.sleep(2)
        if srv.poll() is not None: continue
        b=L.LlamaCppBackend.__new__(L.LlamaCppBackend); b._port=port; b._api_key=None
        for think in(False,True):
            for case,(tool,args,ask,text,*more) in CASES.items():
                row=dict(model=repo,case=case,think=think)
                try:
                    kw={"enable_thinking":think}; pl={"tools":TOOLS,"chat_template_kwargs":kw}
                    calls=[{"id":f"call_abc123de{k}","type":"function","function":{"name":x,"arguments":json.dumps(y)}} for k,(x,y) in enumerate(more)]
                    raw=json.dumps(args,ensure_ascii=False).split(MARK,1)[0]; calls.append({"id":"call_zz9","type":"function","function":{"name":tool,"arguments":raw}})
                    o=open_call(calls,text,render=lambda m:b._prompt_ending_in(m,pl),limit=3000); row["opened"]=bool(o)
                    if not o: raise KeyError
                    shown,kept=o; thought="The user wants this done. I will make one call." if think else ""; last={"role":"assistant","content":shown}
                    if thought: last["reasoning_content"]=thought
                    opening=(b._prompt_ending_in(None,pl) or "").rpartition("x")[2]; row["apart"]=bool(opening.strip()) and opening in shown
                    if row["apart"]: last={"role":"assistant","content":"","reasoning_content":f"{thought}\n{shown}".lstrip("\n")}
                    row["shown"]=shown[:90]+" ... "+shown[-60:]; pr=b._prompt_ending_in(last,pl,continue_final_message=True); row["checked"]=bool(pr and pr.endswith(shown))
                    body={**pl,"messages":[{"role":"user","content":ask},last],"continue_final_message":True,"add_generation_prompt":False,"max_tokens":400,"temperature":0.0,"stream":True}; new,leak,th,fin,err="","","",None,None
                    for line in urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=1500):
                        line=line.decode().strip()
                        if not line.startswith("data: ") or line=="data: [DONE]": continue
                        d=json.loads(line[6:]); err=str(d["error"])[:200] if d.get("error") else err
                        for c in d.get("choices") or []:
                            fin=c.get("finish_reason") or fin; dl=c.get("delta") or {}; leak+=dl.get("content") or ""; th+=dl.get("reasoning_content") or ""
                            for tc in dl.get("tool_calls") or []:
                                if tc.get("index",0)==len(more): new+=(tc.get("function") or {}).get("arguments") or ""
                    whole=kept[-1]["function"]["arguments"]+new; row.update(finish=fin,new=new[:200],leak=leak[:120],thought=th[:80],error=err,parses=is_whole({"function":{"arguments":whole}}),kept=whole.startswith(kept[-1]["function"]["arguments"]),end=whole[-160:])
                except urllib.error.HTTPError as e: row["error"]=f"HTTP {e.code} {e.read()[:200]!r}"
                except KeyError: pass
                except Exception as e: row["error"]=f"{type(e).__name__} {str(e)[:200]}"
                rows.append(row); f.write(json.dumps(row,ensure_ascii=False)+"\n"); f.flush(); print(f"[{time.time()-T0:5.0f}s] {repo.split('/')[1][:26]:26} think={int(think)} {case:8}",{k:v for k,v in row.items() if k in("opened","apart","checked","parses","finish","error")},repr(row.get("new","")[:70]),repr(row.get("leak","")[:40]),flush=True)
    finally: srv.terminate(); srv.wait()
print("\nmodel | opened | goes on to a whole call, of 12")
for m in dict.fromkeys(r["model"] for r in rows): R=[r for r in rows if r["model"]==m]; print(m.split("/")[1],"|",sum(bool(r.get("opened")) for r in R),"|",sum(bool(r.get("parses")) for r in R))
