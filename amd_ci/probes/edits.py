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
name,rev="gemma","0314792d7f1f7e229411f620751375812bb9faf2"
model=Path(snapshot_download("unsloth/gemma-4-E2B-it-GGUF",revision=rev,
    allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=work/"model",token=False))
rows=[]
for width in (2048,):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    log=work/"llama.log"
    with log.open("w") as f:
        proc=subprocess.Popen([str(server),"-m",str(next(model.rglob("*.gguf"))),"-c",str(width),"-np","1","-lv","4","-ngl","999","--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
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
            from routes.inference import _build_tool_action_nudge
            from core.inference.tool_call_parser import parse_tool_calls_from_text
            flat={"type":"function","function":{"name":"edit_file","description":"Replace exactly one unique substring in a file. Include surrounding lines in both strings if needed.","parameters":{"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},"required":["path","old_string","new_string"]}}}
            directive=_build_tool_action_nudge(tools=[flat],model_name="gemma-4-E2B-it")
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
                    attempt=dict(path=path,old_string=old,new_string=new)
                    err=tools._edit_file_apply_all(before,[(old,new,False)],path)[-1]
                    assert err.startswith("Error:")
                    history=[dict(role="user",content=prompt),dict(role="assistant",content="",tool_calls=[dict(type="function",id="call_0",function=dict(name="edit_file",arguments=json.dumps(attempt)))]),dict(role="tool",tool_call_id="call_0",name="edit_file",content=err)]
                    history.insert(0,dict(role="system",content=directive))
                    wire=dict(model="local",messages=history,tools=[flat],chat_template_kwargs={"enable_thinking":False},seed=3407,temperature=0,max_tokens=320)
                    response=send("/v1/chat/completions",wire)
                    choice=response["choices"][0]
                    calls=choice["message"].get("tool_calls") or []
                    structured=len(calls)
                    visible=choice["message"].get("content") or ""
                    if not calls and choice['finish_reason']!='length':
                        calls=parse_tool_calls_from_text(visible,allow_incomplete=False,enabled_tool_names={'edit_file'})
                    result="no-edit"
                    if len(calls)==1 and calls[0]["function"]["name"]=="edit_file":
                        result="invalid"
                        try:
                            proposed=json.loads(calls[0]["function"]["arguments"])
                            if isinstance(proposed,dict) and proposed.get("path")==path:
                                edits,error=tools._edit_file_parse_edits([proposed])
                                if not error:
                                    updated,*_,error=tools._edit_file_apply_all(before,edits,path)
                                    result="rejected" if error else ("correct" if updated==expected else "wrong")
                        except (TypeError,ValueError):
                            pass
                    row=dict(native=structured,parsed=len(calls),visible_chars=len(visible),ext=ext,index=index,result=result,usage=response["usage"],finish=choice["finish_reason"],hint="File excerpts:" in err)
                    print("RESULT",row,flush=True)
                    rows.append(row)
                    Path(args.out).write_text(json.dumps(dict(gpu=gpu,rows=rows)))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
            print(log.read_text(errors="replace")[-1300:])
