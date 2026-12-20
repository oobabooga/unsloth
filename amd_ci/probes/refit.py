import argparse, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request,urlopen
from urllib.error import HTTPError

parser=argparse.ArgumentParser()
parser.add_argument("--state")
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
from test_no_progress_tool_results import _make_backend,_sse,_call,_done,_WEB_SEARCH_TOOL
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
model=Path(snapshot_download("unsloth/Qwen3.5-0.8B-MTP-GGUF",revision="cf8a611f6ed2c2060046219a19f12cd3d5ecd67c",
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
            with urlopen(req,timeout=90) as r:
                return json.load(r)
        def count(messages,sysmsg=None,tools=None,**kwargs):
            payload=dict(messages=messages,chat_template_kwargs=dict(enable_thinking=False))
            if tools:payload["tools"]=tools
            prompt=send("/apply-template",payload)["prompt"]
            return len(send("/tokenize",dict(content=prompt,parse_special=True,add_special=False))["tokens"])
        rows=[]
        for width in (1000,1590):
            for rounds in (1,3):
                with pytest.MonkeyPatch.context() as mp:
                    payloads=[]
                    backend=_make_backend(mp,[[_call("winning recording"),_done()],[_sse({"content":"fixture"}),_done()]],payloads)
                    backend._effective_context_length=2048
                    mp.setattr(backend,"count_chat_tokens",count)
                    called=[]
                    result="Record of the Year was awarded to Luther by Kendrick Lamar and SZA.\n"+"\n".join(f"Credit check {i}: verified with the original release." for i in range(45))
                    def search(name,args,**kw):
                        called.append(name)
                        return result
                    mp.setattr(tools,"execute_tool",search)
                    messages=[dict(role="user",content="Use the result below. What recording won Record of the Year? Reply only with the title.")]
                    import copy
                    tool=copy.deepcopy(_WEB_SEARCH_TOOL)
                    choices=" Search the awards archive. Available record labels and publication years follow."
                    while count(messages,None,[tool]) < width:
                        choices+=" "+", ".join(f"edition {y}" for y in range(1960,1990))
                        tool["function"]["description"]=choices
                    list(backend.generate_chat_completion_with_tools(messages=messages,tools=[tool],
                        context_overflow="truncate_oldest",max_tool_iterations=rounds,max_tokens=128,enable_thinking=False))
                    assert len(called)==1 and len(payloads)==2,(called,len(payloads))
                    wire=payloads[-1]
                    row=dict(rounds=rounds,target=width,called=called,with_tools=bool(wire.get("tools")),
                        prompt=count(wire["messages"],None,wire.get("tools")),question=count(messages,None,[tool]),
                        retained=any(m.get("role")=="tool" and "Luther" in m["content"] for m in wire["messages"]))
                    wire.update(model="local",stream=False,max_tokens=64,temperature=0,seed=3407,chat_template_kwargs={"enable_thinking":False})
                    wire.pop("stream_options",None)
                    try:
                        r=send("/v1/chat/completions",wire)
                        row.update(status=200,answer=r["choices"][0]["message"].get("content"),usage=r["usage"])
                    except HTTPError as e:
                        row.update(status=e.code,error=e.read()[:380].decode(errors="replace"))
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
