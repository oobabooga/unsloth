import hashlib,json,os,runpy,signal,socket,subprocess,sys,tempfile,time,traceback
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError

MODELS={
 "gemma":("gemma-4-E2B-it","0314792d7f1f7e229411f620751375812bb9faf2"),
 "q35":("Qwen3.5-4B-MTP","86835bf9949e4d14d6860f7910b1340ad4f271a9"),
 "q4":("Qwen4-35B-A3B","3260a77d6f04ad2a5b227b1915b6a1d148140fad"),
 "muse":("Muse-Glimmer-1.5-30B","ed6648bec6218743a833b54606b4ab8a6fce0d87"),
 "nemo":("NemoChonk-Nano-95B-A7B-Preview","230bd63684ec5070de38c6feecec8ce2767de429"),
 "q38":("Qwen3.8-27B","4af51b3542f775b0a8e4b310bfb3f17e01c306c9")}
tag="b13171-mix-036ab38"
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--state",required=True)
parser.add_argument("--checkout",required=True)
parser.add_argument("--out",required=True)
parser.add_argument("--model",required=True)
args=parser.parse_args()
key=args.model
root=Path(__file__).resolve().parent
backend=Path(args.checkout).resolve()/"studio/backend"
sys.path.insert(0,str(backend))
from core.inference import checkpoint
assert backend in Path(checkpoint.__file__).resolve().parents
fits=[checkpoint.fit_checkpoint_context]*2
rows=[]
baseline,added=[json.loads((root/(name+".json")).read_text()) for name in ("newbase","merged")]
def post(path,data):
    if key=="dry":
        if path=="/apply-template":return {"prompt":json.dumps(data)}
        if path=="/tokenize":return {"tokens":range(len(data["content"])//4)}
    req=Request(url+path,data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    try:
        with urlopen(req,timeout=180) as r:return json.load(r)
    except HTTPError as e:raise RuntimeError(e.read()[:360]) from e

def exchange(i,result):
    return [dict(role="assistant",content="",tool_calls=[dict(id=f"call_{i:04d}",type="function",function=dict(name="inspect",arguments=json.dumps(dict(index=i))))]),
        dict(role="tool",tool_call_id=f"call_{i:04d}",name="inspect",content=result)]
def say(role,text):return dict(role=role,content=text)
def params(messages,tools):
    return dict(messages=messages,chat_template_kwargs=dict(enable_thinking=True,reasoning_effort="max" if key=="nemo" else "xhigh"),**({"tools":tools} if tools else {}))
def render(messages,tools=None):
    prompt=post("/apply-template",params(messages,tools))["prompt"]
    return prompt,len(post("/tokenize",dict(content=prompt,parse_special=True,add_special=False))["tokens"])
def case(width,task,arm):
    tools=None
    sysmsg=say("system","Use only the supplied evidence. Report exact values briefly. Say UNKNOWN when unavailable.")
    if task=="receipt":
        replay=added if arm else baseline
        return replay["cases"][str(width)]["messages"],replay["tools"],list(replay["facts"].values())
    i=[2048,4096,8192].index(width)
    if task=="lookup":
        facts=[["Saffron-28","Dove"],["Oak-17","Bishop"],["Lilac-82","Ember"]][i]
        result="Project "+facts[0]+" approved by "+facts[1]+"." if arm else "No room for conversation search results."
        ms=[sysmsg,say("user","Find the project approval in the archive."),*exchange(5,result),say("assistant","Archive checked."),say("user","What is the project code and who approved it?")]
        return ms,tools,facts
    if task=="deploy":
        facts=[["OAK-123","Leno"],["ELM-728","Miri"],["BAY-401","Caro"]][i]
        result="Approved build "+facts[0]+", owner "+facts[1]+"."
        question="Which exact build was approved and who owns it?"
    else:
        facts=[["run_558","east-42"],["run_302","west-71"],["run_746","south-84"]][i]
        result="Retry passed. Final audit "+facts[0]+", region "+facts[1]+"."
        question="Give the successful audit ID and its region."
    history=[sysmsg,say("user","Inspect the release records and propose a plan."),
        *exchange(1,"Log entry pending review. "*2200),*exchange(2,result),*exchange(3,"Release report saved."),
        say("assistant","Plan prepared. Start with validation."),say("user",question)]
    fitted,info=fits[arm](history,context_length=width,max_tokens=width//4,count_tokens=lambda ms:render(ms)[1],
        checkpoint_source=history,can_reset=True,keeps_boundary=True)
    assert info and info["checkpoint_started"] and info["fits"],info
    return fitted,tools,facts
def run():
    errors=0
    for width in [2048,4096,8192]:
        for task in ["deploy","audit","lookup","receipt"]:
            for arm in [int(args.state!='base')]:
                row=dict(model=key,width=width,task=task,arm=arm,revision="production")
                try:
                    ms,tools,facts=case(width,task,arm)
                    prompt,n=render(ms,tools)
                    row.update(facts=facts,seen=sum(v.lower() in prompt.lower() for v in facts),n=n,ids=[m["tool_call_id"] for m in ms if m["role"]=="tool"])
                    room=min(448,width-n-8)
                    if key!="dry":
                        assert room>=80,room
                        response=post("/v1/chat/completions",dict(**params(ms,tools),model="local",temperature=0,seed=3407,
                            **({} if key=="nemo" else {"reasoning_effort":"xhigh"}),max_tokens=room,thinking_budget_tokens=min(256,room//2),stream=False))
                        choice=response["choices"][0]
                        msg=choice["message"]
                        out=msg.get("content") or ""
                        usage=response["usage"]
                        row["reasoning_chars"]=len(msg.get("reasoning_content") or "")
                        row.update(answer=out[:500],hits=sum(v.lower() in out.lower() for v in facts),stop=choice["finish_reason"],
                            calls=[t["function"]["name"] for t in msg.get("tool_calls") or []],prompt=usage["prompt_tokens"],output=usage["completion_tokens"])
                        assert row["prompt"]+row["output"]<=width
                except Exception as e:
                    errors+=1
                    row["error"]=str(e)[:420]
                    if errors<=2:traceback.print_exc()
                print("ABROW",json.dumps(row),flush=True)
                rows.append(row)
                Path(args.out).write_text(json.dumps(dict(rows=rows,gpu=gpu)),encoding="utf-8")
    assert not errors,errors

def live(tmp):
    from huggingface_hub import snapshot_download
    archive=tmp/"app.tar.gz"
    asset=f"app-{tag}-linux-x64-rocm-gfx1151.tar.gz"
    subprocess.run(["curl","-fsSL","--retry","3","--max-time","240","-o",str(archive),f"https://github.com/unslothai/llama.cpp/releases/download/{tag}/{asset}"],check=True)
    with archive.open("rb") as f:assert hashlib.sha256(f.read()).hexdigest()=="b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"
    subprocess.run(["tar","-xzf",str(archive),"-C",str(tmp)],check=True)
    server=next(tmp.rglob("llama-server"))
    dirs={str(p.parent) for p in tmp.rglob("*.so*")}
    os.environ["LD_LIBRARY_PATH"]=":".join(sorted(dirs))+":"+os.getenv("LD_LIBRARY_PATH","")
    import site
    from types import SimpleNamespace
    sys.path.insert(0,str(backend.parent))
    import install_llama_prebuilt as pre
    env=pre.binary_env(server,server.parent,SimpleNamespace(is_linux=True,is_windows=False))
    extra=[str(lib.parent) for p in site.getsitepackages() for lib in Path(p).glob("**/libamdhip64.so*")]
    extra.extend(str(lib.parent) for p in site.getsitepackages() for lib in Path(p).glob("**/libhipblas.so*"))
    env["LD_LIBRARY_PATH"]+=":"+":".join(sorted(set(extra)))
    for lib in tmp.rglob("libggml-hip.so*"):
        subprocess.run(["ldd",str(lib)],env=env)
    subprocess.run([str(server),"--list-devices"],env=env)
    subprocess.run([str(server),"--version"],check=True,env=env)
    name,revision=MODELS[key]
    print("ABMODEL",name,revision,flush=True)
    model=Path(snapshot_download("unsloth/"+name+"-GGUF",revision=revision,allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=Path(os.environ["AMD_CI_WORK"])/("model-"+key),token=False))
    first=sorted(model.rglob("*.gguf"))[0]
    global url,gpu
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    log=tmp/"server.log"
    with log.open("w") as f:
        fit=["--fit","on","--fit-target","1600"] if key in ("muse","q38") else ["-ngl","999"]
        proc=subprocess.Popen([str(server),"-m",str(first),"-c","8192","-np","1","-lv","4",*fit,"--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
        try:
            for _ in range(300):
                if proc.poll() is not None:raise RuntimeError("server failed")
                try:
                    with urlopen(url+"/health",timeout=2) as resp:
                        if resp.status==200:break
                except OSError:time.sleep(1)
            else:raise RuntimeError("server timeout")
            gpu=[l for l in log.read_text(errors="replace").splitlines() if "offloaded" in l or "Device 0" in l]
            print("ABGPU",gpu,flush=True)
            print(log.read_text(errors="replace")[:2000],log.read_text(errors="replace")[-4000:])
            run()
        except Exception:
            print(log.read_text(errors="replace")[-2400:])
            raise
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
if key=="dry":run()
else:
    with tempfile.TemporaryDirectory(dir=os.environ["AMD_CI_WORK"]) as td:live(Path(td).resolve())
