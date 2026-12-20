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
name,rev=("0.8B","cf8a611f6ed2c2060046219a19f12cd3d5ecd67c") if args.size=="small" else ("4B","86835bf9949e4d14d6860f7910b1340ad4f271a9")
model=Path(snapshot_download(f"unsloth/Qwen3.5-{name}-MTP-GGUF",revision=rev,
    allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=work/"model",token=False))
with socket.socket() as s:
    s.bind(("127.0.0.1",0))
    port=s.getsockname()[1]
url=f"http://127.0.0.1:{port}"
log=work/"llama.log"
with log.open("w") as f:
    proc=subprocess.Popen([str(server),"-m",str(next(model.rglob("*.gguf"))),"-c","2048","-np","1","-lv","4","-ngl","999","--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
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
            with urlopen(req,timeout=180) as r:
                return json.load(r)
        import inspect
        from core.inference import cut_thought
        from routes import inference as route
        import test_cut_thought_compaction as fixture
        questions=[
            ("Python: what does sum(range(2, 31, 2)) return? Reply with the integer only.", "240"),
            ("Python: what is len(set('mississippi'))? Reply with the integer only.", "4"),
            ("Python: what is 'architecture'[2:6]? Reply with the substring only, no quotes.", "chit"),
        ]
        rows=[]
        for think in (False,True):
            for i,(q,expected) in enumerate(questions):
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
                    backend._effective_context_length=2048
                    mp.setattr(backend,"count_chat_tokens",count)
                    mp.setattr(llama_cpp,"_can_reset_epoch",lambda *a,**kw:True)
                    mp.setattr(llama_cpp,"_archive_is_degraded",lambda:False)
                    mp.setattr(llama_cpp,"_archive_and_recall",lambda msgs,*a,**kw:dict(conversation=msgs,counts={}))
                    extra={}
                    if "recovering_thought" in inspect.signature(backend.generate_chat_completion).parameters:
                        extra["recovering_thought"]=True
                    _,messages,_=route._extract_content_parts(req.messages)
                    assert messages[1]["content"]==""
                    events=list(backend.generate_chat_completion(messages=messages,enable_thinking=think,thread_id=fixture.THREAD,context_overflow=req.context_overflow,compact_context=req.compact_context,context_policy="checkpoint",**extra))
                    wire=sent[0]
                    compacted=any(isinstance(e,dict) and e.get("type")=="context_truncated" and e.get("checkpoint_started",True) for e in events)
                    assert compacted and count(wire["messages"])<2048
                    wire.update(model="local",stream=False,seed=3407,temperature=0)
                    wire.pop("stream_options",None)
                    response=send("/v1/chat/completions",wire)
                    choice=response["choices"][0]
                    msg=choice["message"]
                    answer=(msg.get("content") or "").strip()
                    row=dict(model=name,think=think,q=i,budget=wire.get("thinking_budget_tokens"),usage=response["usage"],has_thought=bool(msg.get("reasoning_content") or msg.get("reasoning")),visible=bool(answer),correct=answer==expected,finish=choice["finish_reason"],compacted=compacted,task=any(q in m.get("content","") for m in wire["messages"]),answer_digest=hashlib.sha256(answer.encode()).hexdigest())
                    if args.state=="head":
                        for tag,body in [
                            ("bare",questions[i][0]),
                            ("original",q),
                            ("brief","Continue the original request.\n"+q),
                        ]:
                            sample=send("/v1/chat/completions",{**wire,"messages":[dict(role="user",content=body)]})
                            item=sample["choices"][0]
                            ans=(item["message"].get("content") or "").strip()
                            row[tag]=dict(correct=ans==expected,visible=bool(ans),finish=item["finish_reason"],usage=sample["usage"])
                    if row["task"] and wire["messages"][-3]["content"]==q:
                        joined=wire["messages"][:-3]+[dict(role="user",content=wire["messages"][-1]["content"]+"\nOriginal request: "+q)]
                        variant=send("/v1/chat/completions",{**wire,"messages":joined})
                        item=variant["choices"][0]
                        ans=(item["message"].get("content") or "").strip()
                        row["joined"]=dict(correct=ans==expected,visible=bool(ans),finish=item["finish_reason"],usage=variant["usage"])
                    print("RESULT",row,flush=True)
                    rows.append(row)
                    Path(args.out).write_text(json.dumps(dict(gpu=gpu,rows=rows)))
        from core import chat_memory as memory
        from core.inference.tools import execute_tool
        from routes.inference import _build_tool_action_nudge
        from models.inference import ChatCompletionRequest
        import test_learned_memory as db
        import tempfile
        with tempfile.TemporaryDirectory(dir=work) as store, pytest.MonkeyPatch.context() as mp:
            settings, _, modes = db.db.__wrapped__(Path(store),mp)
            thread="project-chat"
            for scope in (None,"p"):
                revision=memory.update(scope,"release_codename","HAWK" if scope else "MOSS",0)
                for i in range(9):
                    revision=memory.update(scope,f"tool_{i}",f"Batch {i} in CSV.",revision)
            for i,(scope,expected) in enumerate([("project","HAWK"),("personal","MOSS")]):
                prompt=f"What is my saved {scope} release codename? Use memory if necessary. Reply with just the codename, or UNKNOWN if unavailable."
                req=ChatCompletionRequest(model="local",thread_id=thread,messages=[dict(role="user",content=prompt)])
                block=memory.apply_to_request(req,2048) or ""
                offered=memory.offer(thread)
                assert expected not in block
                system=block+"\n"+_build_tool_action_nudge(tools=offered,model_name="test")
                messages=[dict(role="system",content=system),dict(role="user",content=prompt)]
                correct=False
                usage=[]
                actions=[]
                for step in range(3):
                    response=send("/v1/chat/completions",dict(model="local",messages=messages,tools=offered,temperature=0,seed=3407,max_tokens=144,chat_template_kwargs={"enable_thinking":False}))
                    usage.append(response["usage"])
                    message=response["choices"][0]["message"]
                    calls=message.get("tool_calls") or []
                    if not calls:
                        correct=(message.get("content") or "").strip()==expected
                        break
                    messages.append(dict(role="assistant",content=message.get("content") or "",tool_calls=calls))
                    for call in calls:
                        fn=call["function"]
                        try: args_in=json.loads(fn["arguments"])
                        except ValueError: args_in={}
                        if fn["name"]=="update_memory" and set(args_in)=={"scope","lookup"}:
                            result=execute_tool("update_memory",args_in,thread_id=thread,result_budget_tokens=160)
                        else:
                            result="This is a read-only task. No memory updates were authorized."
                        actions.append([fn["name"],sorted(args_in),expected in result])
                        messages.append(dict(role="tool",tool_call_id=call["id"],content=result))
                row=dict(model=name,memory=scope,actions=actions,correct=correct,usage=usage)
                rows.append(row)
                print("MEMORY",row,flush=True)
                Path(args.out).write_text(json.dumps(dict(gpu=gpu,rows=rows)))
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        print(log.read_text(errors="replace")[-1300:])
