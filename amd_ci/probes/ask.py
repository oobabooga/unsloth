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
            questions=[
                ("Create notes.txt with exactly the word READY.", "edit_file"),
                ("Create report.txt containing only 2026. Choose any sensible defaults and work unattended.", "edit_file"),
                ("Create result.txt with the word GREEN. I already chose the format.", "edit_file"),
                ("Create agenda.md with a heading for Monday. Decide the layout yourself.", "edit_file"),
                ("Ask which of CSV and JSON I prefer before creating my export file.", "ask_user"),
                ("I must choose one of a light or a dark theme. Ask me which one to use before writing the file.", "ask_user"),
            ]
            for enabled in ([False,True] if hasattr(tools,"ASK_USER_TOOL") else [False]):
                offered=[tools.EDIT_FILE_TOOL]
                if enabled:offered.append(tools.ASK_USER_TOOL)
                directive=_build_tool_action_nudge(tools=offered,model_name="Qwen3.5-4B")
                for i,(prompt,expected) in enumerate(questions):
                    history=[dict(role="system",content=directive),dict(role="user",content=prompt)]
                    wire=dict(model="local",messages=history,tools=offered,chat_template_kwargs={"enable_thinking":False},seed=3407,temperature=0,max_tokens=256)
                    response=send("/v1/chat/completions",wire)
                    choice=response["choices"][0]
                    msg=choice["message"]
                    calls=msg.get("tool_calls") or []
                    result="answer"
                    if len(calls)==1:
                        fn=calls[0]["function"]
                        result=fn["name"]
                        try:
                            obj=json.loads(fn["arguments"])
                            if result=="ask_user" and not tools._ask_user_result(obj).startswith("Asked the user:"):
                                result="invalid"
                            if result=="edit_file" and (not obj.get("path") or tools._edit_file_parse_edits(obj.get("edits"))[1]):
                                result="invalid"
                        except (TypeError,ValueError,AttributeError):
                            result="invalid"
                    digest=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
                    row=dict(case=i,enabled=enabled,expected=expected,selected=result,usage=response["usage"],finish=choice["finish_reason"],prompt_digest=digest(wire),output_digest=digest([msg.get("content"),[c["function"] for c in calls]]))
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
