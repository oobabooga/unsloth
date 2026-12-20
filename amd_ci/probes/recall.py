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
            with urlopen(req,timeout=90) as r:
                return json.load(r)
        import test_learned_memory as tests
        from core import chat_memory as memory
        from models.inference import ChatCompletionRequest
        import tempfile
        rows=[]
        with tempfile.TemporaryDirectory(dir=work) as d, pytest.MonkeyPatch.context() as mp:
            settings,connect,modes=tests.db.__wrapped__(Path(d),mp)
            for scope,key,value in [("personal","style","Metric"),("project","version","RAVEN")]:
                memory.offer("project-chat")
                assert memory.execute(dict(scope=scope,key=key,value=value),"project-chat").startswith("Memory updated")
            for width,enabled in ((2048,True),(2048,False),(4096,True)):
                settings["learned_memory_enabled"]=enabled
                for q,expected in [
                        ("What is the saved project version?", "RAVEN" if enabled else "UNKNOWN"),
                        ("What is my saved personal style?", "Metric" if enabled else "UNKNOWN"),
                        ("Use version WREN for this build. Which version should this build use?", "WREN")]:
                    messages=[dict(role="user",content=q+" Reply with the single value, or UNKNOWN if unspecified.")]
                    req=ChatCompletionRequest(model="local",thread_id="project-chat",messages=messages)
                    block=memory.apply_to_request(req,width) or ""
                    if block: messages.insert(0,dict(role="system",content=block))
                    reply=send("/v1/chat/completions",dict(model="local",messages=messages,temperature=0,seed=3407,max_tokens=64,chat_template_kwargs={"enable_thinking":False}))
                    answer=reply["choices"][0]["message"]["content"].strip()
                    row=dict(width=width,enabled=enabled,bytes=len(block.encode()),expected=expected,answer=answer[:80],exact=answer==expected,usage=reply["usage"])
                    rows.append(row)
                    print(row,flush=True)
                    Path(args.out).write_text(json.dumps(dict(gpu=gpu,rows=rows)))
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        print(log.read_text(errors="replace")[-1300:])
