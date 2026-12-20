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

sys.path.insert(0,str(Path(args.checkout).resolve()/"studio/backend"))
from core.inference import checkpoint
import inspect
if args.state!="head":
    Path(args.out).write_text(json.dumps({"mode":"preflight","devices":devices,
        "receipts":"retain_tool_receipts" in inspect.signature(checkpoint.fit_checkpoint_context).parameters}))
    sys.exit()
model=Path(snapshot_download("unsloth/gemma-4-E2B-it-GGUF",revision="0314792d7f1f7e229411f620751375812bb9faf2",
    allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=work/"model",token=False))

def send(path,params):
    return urlopen(Request(url+path,data=json.dumps(params).encode(),headers={"Content-Type":"application/json"}),timeout=120)
def one(prompt,n):
    start=time.monotonic()
    first=None
    answer=""
    timings=None
    with send("/completion",dict(prompt=prompt,n_predict=n,cache_prompt=False,stream=True,
            ignore_eos=True,temperature=0,seed=3407)) as res:
        for line in res:
            if not line.startswith(b"data: ") or b"[DONE]" in line:continue
            event=json.loads(line[6:])
            if event.get("content"):
                if first is None:first=1000*(time.monotonic()-start)
                answer+=event["content"]
            if event.get("timings"):timings=event["timings"]
    assert timings and first,(timings,first)
    return dict(ttft=first,hash=hashlib.sha256(answer.encode()).hexdigest(),**timings)
rows=[]
for index,arm in enumerate("AAAA"+"BBA"+"ABBA"):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    log=work/"llama.log"
    with log.open("w") as f:
        proc=subprocess.Popen([str(server),"-m",str(next(model.rglob("*.gguf"))),"-c","4096","-np","1","-lv","4","-ngl","999","--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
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
            assert any("offloaded 36/36" in l for l in gpu)
            prefix=Path(__file__).resolve().parent
            payload=json.loads((prefix/("newbase.json" if arm=="A" else "final.json")).read_text())
            def template(payload):
                with send("/apply-template",dict(**payload,chat_template_kwargs={"enable_thinking":False})) as r:
                    return json.load(r)["prompt"]
            normal=template(dict(messages=[{"role":"user","content":"List the following record numbers in reverse order. "+", ".join(str(i) for i in range(128))}]))
            active=template(payload)
            one("List every month in order",16)
            for kind,prompt in [("control",normal),("reset",active)]:
                res=one(prompt,64)
                row=dict(index=index,arm=arm,kind=kind,prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),**res)
                row["peak_rss_kib"]=next(int(l.split()[1]) for l in Path(f"/proc/{proc.pid}/status").read_text().splitlines() if l.startswith("VmHWM"))
                rows.append(row)
                print("SAMPLE",row,flush=True)
        finally:
            if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
            proc.wait(timeout=30)
    Path(args.out).write_text(json.dumps(dict(gpu=gpu,rows=rows)))
