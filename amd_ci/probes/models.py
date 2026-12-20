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
name,rev={
 "gemma":("gemma-4-E2B-it","0314792d7f1f7e229411f620751375812bb9faf2"),
 "q4":("Qwen4-35B-A3B","3260a77d6f04ad2a5b227b1915b6a1d148140fad"),
 "muse":("Muse-Glimmer-1.5-30B","ed6648bec6218743a833b54606b4ab8a6fce0d87"),
 "nemo":("NemoChonk-Nano-95B-A7B-Preview","230bd63684ec5070de38c6feecec8ce2767de429"),
 "q38":("Qwen3.8-27B","4af51b3542f775b0a8e4b310bfb3f17e01c306c9")}[args.size]
model=Path(snapshot_download(f"unsloth/{name}-GGUF",revision=rev,
    allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=work/"model",token=False))
with socket.socket() as s:
    s.bind(("127.0.0.1",0))
    port=s.getsockname()[1]
url=f"http://127.0.0.1:{port}"
log=work/"llama.log"
with log.open("w") as f:
    fit=["--fit","on","--fit-target","1600"] if args.size in ("muse","q38") else ["-ngl","999"]
    proc=subprocess.Popen([str(server),"-m",str(sorted(model.rglob("*.gguf"))[0]),"-c","2048","-np","1","-lv","4",*fit,"--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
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
            with urlopen(req,timeout=600) as r:
                return json.load(r)
        questions=[
            ("Sum the even integers from 2 to 30 inclusive. Return the integer only.", "240"),
            ("An order has 18 boxes of 24 units. Six units from each box are returned. How many remain? Return the integer only.", "324"),
            ("A bus left at 09:45. It ran 37 minutes, stopped 13 minutes and ran 26 minutes. Return its final time in HH:MM.", "11:01"),
        ]
        def count(messages,*a,**kw):
            text=send("/apply-template",dict(messages=messages,chat_template_kwargs=settings))["prompt"]
            return len(send("/tokenize",dict(content=text,parse_special=True,add_special=False))["tokens"])
        rows=[]
        settings={"enable_thinking":True,"reasoning_effort":"max" if args.size=="nemo" else "xhigh"}
        for n in (1150,1450):
            for i,(q,expected) in enumerate(questions):
                prompt=[dict(role="user",content=q)]
                prompt[0]["content"]="Ignore the unrelated archive below.\n"+" sku"*((n-count(prompt))//2)+"\n"+q
                with pytest.MonkeyPatch.context() as mp:
                    sent=[]
                    backend=_make_backend(mp,[[_sse({"content":"fixture"}),_finish("stop"),_done()]],sent)
                    backend._effective_context_length=2048
                    mp.setattr(backend,"count_chat_tokens",count)
                    mp.setattr(llama_cpp,"_can_reset_epoch",lambda *a,**kw: True)
                    mp.setattr(llama_cpp,"_archive_write_failed",lambda:False)
                    list(backend.generate_chat_completion(messages=prompt,enable_thinking=True,thread_id="budget-fixture",context_overflow="truncate_oldest",context_policy="checkpoint"))
                    wire=sent[0]
                    wire.update(model="local",stream=False,seed=3407,chat_template_kwargs=settings)
                    wire.pop("stream_options",None)
                    response=send("/v1/chat/completions",wire)
                    choice=response["choices"][0]
                    msg=choice["message"]
                    answer=(msg.get("content") or "").strip()
                    row=dict(model=name,temperature=wire["temperature"],q=i,target=n,budget=wire.get("thinking_budget_tokens"),usage=response["usage"],has_thought=bool(msg.get("reasoning_content") or msg.get("reasoning")),visible=bool(answer),correct=answer==expected,finish=choice["finish_reason"])
                    print("RESULT",row,flush=True)
                    if not answer and row["finish"]=="length" and row["has_thought"]:
                        from core.inference import cut_thought
                        thought=msg.get("reasoning_content") or msg.get("reasoning")
                        row["recovery"]={}
                        for mode in ("note",):
                            original=thought
                            tries=[]
                            row["recovery"][mode]=tries
                            for step in range(1):
                                follow=dict(wire,seed=3408+step)
                                note=cut_thought.note(False,None)
                                messages=[dict(role="user",content=q)]
                                if mode=="resume":
                                    messages.append(dict(role="assistant",reasoning_content=original[-1024:],content=""))
                                    follow.update(continue_final_message=True,add_generation_prompt=False)
                                else:
                                    if mode=="tail":
                                        messages.append(dict(role="assistant",content="Working notes (unverified):\n"+original[-768:]))
                                    messages.append(dict(role="user",content=note+"\nOriginal request: "+q))
                                follow["messages"]=messages
                                try:
                                    reply=send("/v1/chat/completions",follow)
                                except HTTPError as exc:
                                    tries.append(dict(error=exc.code))
                                    break
                                c=reply["choices"][0]
                                m=c["message"]
                                ans=(m.get("content") or "").strip()
                                tries.append(dict(usage=reply["usage"],visible=bool(ans),correct=ans==expected,finish=c["finish_reason"]))
                                if ans or c["finish_reason"]!="length":
                                    break
                                original=m.get("reasoning_content") or m.get("reasoning") or ""
                                if not original:
                                    break
                            print("RETRY",mode,tries,flush=True)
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
