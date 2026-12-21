import argparse, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request,urlopen
from urllib.error import HTTPError

parser=argparse.ArgumentParser()
parser.add_argument("--state")
parser.add_argument("--size",default="small")
parser.add_argument("--checkout")
parser.add_argument("--out")
parser.add_argument("--check",action="store_true")
args=parser.parse_args()
if args.check:sys.exit()

from huggingface_hub import snapshot_download
sys.path.insert(0,str(Path(args.checkout).resolve()/"studio"))
import install_llama_prebuilt as pre
work=Path(os.environ["AMD_CI_WORK"])/"hopmodel"
work.mkdir(exist_ok=True)

sys.path[:0]=[str(Path(args.checkout).resolve()/p) for p in ("studio/backend/tests","studio/backend","tests/_shared")]
try:
    import pytest
except ImportError:
    subprocess.run([sys.executable,"-m","pip","install","pytest"],check=True)
    import pytest
from test_length_truncated_reasoning_continuation import _make_backend,_sse,_done,_finish
from core.inference import llama_cpp
from core.inference import tools
if args.state=="merge":
    Path(args.out).write_text(json.dumps(dict(mode="skipped integration recovery",_skipped=True)))
    sys.exit()
tag="b13171-mix-036ab38"
archive=work/"app.tar.gz"
if not archive.exists():
    url=f"https://github.com/unslothai/llama.cpp/releases/download/{tag}/app-{tag}-linux-x64-rocm-gfx1151.tar.gz"
    subprocess.run(["curl","-fsSL","--retry","3","--max-time","240","-o",str(archive),url],check=True)
assert hashlib.sha256(archive.read_bytes()).hexdigest()=="b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"
if not list(work.rglob("llama-server")):subprocess.run(["tar","-xzf",str(archive),"-C",str(work)],check=True)
server=next(work.rglob("llama-server"))
env=pre.binary_env(server,server.parent,SimpleNamespace(is_linux=True,is_windows=False))
devices=subprocess.check_output([str(server),"--list-devices"],stderr=subprocess.STDOUT,env=env,text=True)
print(devices,flush=True)
MODELS={
 "gemma":("gemma-4-E2B-it","0314792d7f1f7e229411f620751375812bb9faf2"),
 "q35":("Qwen3.5-4B-MTP","86835bf9949e4d14d6860f7910b1340ad4f271a9"),
 "q4":("Qwen4-35B-A3B","3260a77d6f04ad2a5b227b1915b6a1d148140fad"),
 "muse":("Muse-Glimmer-1.5-30B","ed6648bec6218743a833b54606b4ab8a6fce0d87"),
 "nemo":("NemoChonk-Nano-95B-A7B-Preview","230bd63684ec5070de38c6feecec8ce2767de429"),
 "q38":("Qwen3.8-27B","4af51b3542f775b0a8e4b310bfb3f17e01c306c9")}
name,rev=MODELS[args.size]
model=Path(snapshot_download(f"unsloth/{name}-GGUF",revision=rev, allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=work/"model",token=False))
fit=["--fit","on","--fit-target","1600"] if args.size in ("muse","q38") else ["-ngl","999"]
rows=[]
for width in (2048,4096,8192):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    log=work/"llama.log"
    with log.open("w") as f:
        proc=subprocess.Popen([str(server),"-m",str(sorted(model.rglob("*.gguf"))[0]),"-c",str(width),"-np","1","-lv","4",*fit,"--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
        try:
            for _ in range(240):
                if proc.poll() is not None:raise RuntimeError("server failed")
                try:
                    with urlopen(url+"/health",timeout=2) as resp:
                        if resp.status==200:break
                except OSError:time.sleep(1)
            else:raise RuntimeError("server timeout")
            gpu=[l for l in log.read_text(errors="replace").splitlines() if "offloaded" in l or "ROCm0" in l]
            print("GPU",gpu,flush=True)
            def send(path,body):
                req=Request(url+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
                with urlopen(req,timeout=480) as r:
                    return json.load(r)
            if width==2048:
                scenarios=[
                    ("ini","[{key}]","limit=4","limit=8",["prod","staging","canary"]),
                    ("py","def {key}():","    return False","    return True",["download","upload","sync"]),
                    ("toml","[queue.{key}]","timeout = 30","timeout = 90",["reports","notifications","transfers"]),
                    ("css",".{key} {{","  color: grey;","  color: green;",["title","success","subtitle"]),
                ]
                for ext,header,old,new,keys in scenarios:
                    for index,key in enumerate(keys):
                        path=f"app.{ext}"
                        def file_text(target):
                            return "\n".join(header.format(key=k)+"\n"+(new if i==target else old)+("\n}" if ext=="css" else "")+"\n" for i,k in enumerate(keys))
                        before=file_text(None)
                        expected=file_text(index)
                        prompt=f"In {path} change {old!r} to {new!r} only for {key}. Keep the rest byte-identical. Use edit_file."
                        attempt=dict(path=path,edits=[dict(old_string=old,new_string=new)])
                        err=tools._edit_file_apply_all(before,[(old,new,False)],path)[-1]
                        assert err.startswith("Error:")
                        history=[dict(role="user",content=prompt),dict(role="assistant",content="",tool_calls=[dict(type="function",id="call_0",function=dict(name="edit_file",arguments=json.dumps(attempt)))]),dict(role="tool",tool_call_id="call_0",name="edit_file",content=err)]
                        wire=dict(model="local",messages=history,tools=[tools.EDIT_FILE_TOOL],chat_template_kwargs={"enable_thinking":False},seed=3407,temperature=0,max_tokens=320)
                        try:
                            response=send("/v1/chat/completions",wire)
                        except HTTPError as exc:
                            rows.append(dict(error=exc.code,width=width,case=len(rows)))
                            Path(args.out).write_text(json.dumps(dict(model=name,gpu=gpu,rows=rows)))
                            continue
                        choice=response["choices"][0]
                        calls=choice["message"].get("tool_calls") or []
                        result="no-edit"
                        if len(calls)==1 and calls[0]["function"]["name"]=="edit_file":
                            result="invalid"
                            try:
                                proposed=json.loads(calls[0]["function"]["arguments"])
                                if isinstance(proposed,dict) and proposed.get("path")==path:
                                    edits,error=tools._edit_file_parse_edits(proposed.get("edits"))
                                    if not error:
                                        updated,*_,error=tools._edit_file_apply_all(before,edits,path)
                                        result="rejected" if error else ("correct" if updated==expected else "wrong")
                            except (TypeError,ValueError):
                                pass
                        row=dict(ext=ext,index=index,result=result,usage=response["usage"],finish=choice["finish_reason"],hint="File excerpts:" in err)
                        print("RESULT",row,flush=True)
                        rows.append(row)
                        Path(args.out).write_text(json.dumps(dict(model=name,gpu=gpu,rows=rows)))
            import inspect
            from core.inference import cut_thought
            from routes import inference as route
            import test_cut_thought_compaction as fixture
            questions=[
                ("Python: what does sum(range(2, 31, 2)) return? Reply with the integer only.", "240"),
                ("Python: what is len(set('mississippi'))? Reply with the integer only.", "4"),
                ("Python: what is 'architecture'[2:6]? Reply with the substring only, no quotes.", "chit"),
                ("Harbor Awards Best Duo. Bulletin:7 provisionally named North Street. Correction:9 supersedes it with Mira and Sol. Return only the corrected duo name.", "Mira and Sol"),
                ("Deployment test report: api exit=0, ui exit=1, cli exit=0. Which component failed? Reply with its lowercase name only.", "ui"),
            ]

            for think in (False,True):
                for i,(q,expected) in enumerate(questions):
                    if i<3:continue
                    q = ("Audit these inventory checks as a group. Only answer the last line.\n"
                         + "".join(f"Record {n} passed the field validation check. Keep it unchanged.\n" for n in range(16))
                         + q)
                    def count(messages,*a,**kw):
                        text=send("/apply-template",dict(messages=messages,chat_template_kwargs={"enable_thinking":think}))["prompt"]
                        return len(send("/tokenize",dict(content=text,parse_special=True,add_special=False))["tokens"])
                    with pytest.MonkeyPatch.context() as mp:
                        cut_thought._reset_for_tests()
                        fixture.persisted.__wrapped__(mp)
                        saved=fixture.archived.__wrapped__(mp,work)
                        text="\n".join(f"Case {n}: inspected a separate test in the helper module. No change needed." for n in range(125))+"\nNext verify the requested Python expression."
                        fixture._marked(text)
                        req=fixture._request(messages=[dict(role="user",content=q),dict(role="assistant",content="",reasoning_content=text)],continue_final_message=True,context_policy="checkpoint")
                        note=route._recover_cut_thought(req)
                        assert note and req.compact_context and saved and not req.continue_final_message
                        sent=[]
                        backend=_make_backend(mp,[[_sse({"content":"fixture"}),_finish("stop"),_done()]],sent)
                        backend._effective_context_length=width
                        mp.setattr(backend,"count_chat_tokens",count)
                        mp.setattr(llama_cpp,"_can_reset_epoch",lambda *a,**kw:True)
                        mp.setattr(llama_cpp,"_archive_is_degraded",lambda:False)
                        mp.setattr(llama_cpp,"_archive_and_recall",lambda msgs,*a,**kw:dict(conversation=msgs,counts={}))
                        extra={}
                        if "recovering_thought" in inspect.signature(backend.generate_chat_completion).parameters:
                            extra["recovering_thought"]=note[0].partition("\nOriginal request:")[0] if note[2] else False
                        _,messages,_=route._extract_content_parts(req.messages)
                        assert messages[1]["content"]==""
                        events=list(backend.generate_chat_completion(messages=messages,enable_thinking=think,thread_id=fixture.THREAD,context_overflow=req.context_overflow,compact_context=req.compact_context,context_policy="checkpoint",**extra))
                        wire=sent[0]
                        compacted=any(isinstance(e,dict) and e.get("type")=="context_truncated" and e.get("checkpoint_started",True) for e in events)
                        assert compacted and count(wire["messages"])<width
                        wire.update(model="local",stream=False,seed=3407,temperature=0)
                        wire.pop("stream_options",None)
                        try:
                            response=send("/v1/chat/completions",wire)
                        except HTTPError as exc:
                            rows.append(dict(error=exc.code,width=width,case=len(rows)))
                            Path(args.out).write_text(json.dumps(dict(model=name,gpu=gpu,rows=rows)))
                            continue
                        choice=response["choices"][0]
                        msg=choice["message"]
                        answer=(msg.get("content") or "").strip()
                        row=dict(roles=[m["role"] for m in wire["messages"]],width=width,model=name,think=think,q=i,budget=wire.get("thinking_budget_tokens"),usage=response["usage"],has_thought=bool(msg.get("reasoning_content") or msg.get("reasoning")),visible=bool(answer),correct=answer==expected,finish=choice["finish_reason"],compacted=compacted,task=any(q in m.get("content","") for m in wire["messages"]),answer_digest=hashlib.sha256(answer.encode()).hexdigest())
                        print("RESULT",row,flush=True)
                        rows.append(row)
                        Path(args.out).write_text(json.dumps(dict(model=name,gpu=gpu,rows=rows)))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            print(log.read_text(errors="replace")[-1300:])
