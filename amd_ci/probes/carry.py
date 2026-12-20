import argparse, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request,urlopen
from urllib.error import HTTPError

parser=argparse.ArgumentParser()
parser.add_argument("--state")
parser.add_argument("--ctx",type=int,default=2048)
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
    proc=subprocess.Popen([str(server),"-m",str(next(model.rglob("*.gguf"))),"-c",str(args.ctx),"-np","1","-lv","4","-ngl","999","--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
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
        questions=[
            ("Sum the even integers from 2 to 30 inclusive. Return the integer only.", "240"),
            ("An order has 18 boxes of 24 units. Six units from each box are returned. How many remain? Return the integer only.", "324"),
            ("A bus left at 09:45. It ran 37 minutes, stopped 13 minutes and ran 26 minutes. Return its final time in HH:MM.", "11:01"),
        ]
        def count(messages,*a,**kw):
            text=send("/apply-template",dict(messages=messages,chat_template_kwargs={"enable_thinking":True}))["prompt"]
            return len(send("/tokenize",dict(content=text,parse_special=True,add_special=False))["tokens"])
        rows=[]
        for n in (1150,1450):
            for i,(q,expected) in enumerate(questions):
                if args.ctx==2048 and i!=2: continue
                prompt=[dict(role="user",content=q)]
                prompt[0]["content"]="Ignore the unrelated archive below.\n"+" sku"*((n-count(prompt))//2)+"\n"+q
                with pytest.MonkeyPatch.context() as mp:
                    sent=[]
                    backend=_make_backend(mp,[[_sse({"content":"fixture"}),_finish("stop"),_done()]],sent)
                    backend._effective_context_length=args.ctx
                    mp.setattr(backend,"count_chat_tokens",count)
                    mp.setattr(llama_cpp,"_can_reset_epoch",lambda *a,**kw: True)
                    mp.setattr(llama_cpp,"_archive_write_failed",lambda:False)
                    list(backend.generate_chat_completion(messages=prompt,enable_thinking=True,thread_id="budget-fixture",context_overflow="truncate_oldest",context_policy="checkpoint"))
                    wire=sent[0]
                    wire.update(model="local",stream=False,seed=3407)
                    wire.pop("stream_options",None)
                    response=send("/v1/chat/completions",wire)
                    choice=response["choices"][0]
                    msg=choice["message"]
                    answer=(msg.get("content") or "").strip()
                    row=dict(ctx=args.ctx,model=name,temperature=wire["temperature"],q=i,target=n,budget=wire.get("thinking_budget_tokens"),usage=response["usage"],has_thought=bool(msg.get("reasoning_content") or msg.get("reasoning")),visible=bool(answer),correct=answer==expected,finish=choice["finish_reason"])
                    print("RESULT",row,flush=True)
                    if not answer and row["finish"]=="length" and row["has_thought"]:
                        from core.inference import cut_thought
                        thought=msg.get("reasoning_content") or msg.get("reasoning")
                        row["recovery"]={}
                        for mode in ("resume","handoff"):
                            original=thought
                            tries=[]
                            row["recovery"][mode]=tries
                            for step in range(1):
                                follow=dict(wire,seed=3408+step)
                                note=cut_thought.note(False,None)
                                messages=[dict(role="user",content=q)]
                                tokens=send("/tokenize",dict(content=original,add_special=False))["tokens"]
                                segment=send("/detokenize",dict(tokens=tokens[-(args.ctx//3):-8]))["content"]
                                if mode=="resume":
                                    messages.append(dict(role="assistant",reasoning_content=segment,content=""))
                                    follow.update(continue_final_message=True,add_generation_prompt=False)
                                else:
                                    messages.append(dict(role="assistant",content="Progress on the previous step (unverified):"+segment))
                                    messages.append(dict(role="user",content="Continue from that step. "+q))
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
