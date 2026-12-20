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
for path in ("outputs/final24626","temp/hotpot24626","temp"):
    (work/path).mkdir(parents=True,exist_ok=True)
if args.state == "merge":
    Path(args.out).write_text(json.dumps({"mode":"head answers only"}))
    sys.exit()
from huggingface_hub import hf_hub_download
hf_hub_download("hotpotqa/hotpot_qa","distractor/validation-00000-of-00001.parquet",
    repo_type="dataset",revision="1908d6afbbead072334abe2965f91bd2709910ab",
    local_dir=work/"temp/hotpot24626",token=False)
import importlib.util
if importlib.util.find_spec("pyarrow") is None:
    subprocess.run(["uv","pip","install","--python",sys.executable,"pyarrow"],check=True)
arm="before" if args.state=="base" else "after"
subprocess.run([sys.executable,str(Path(__file__).resolve().with_name("hotpot_24626.py")),
                str(Path(args.checkout).resolve()),arm],cwd=work,check=True)
cases=[row for a in ["before",arm] for row in json.loads((work/f"temp/hops-{a}.json").read_text())]
assert len(cases)==48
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
if args.state=="base":
    Path(args.out).write_text(json.dumps(dict(devices=devices,inputs=len(cases),mode="device check only")))
    sys.exit()
model=Path(snapshot_download("unsloth/gemma-4-E2B-it-GGUF",revision="0314792d7f1f7e229411f620751375812bb9faf2",
    allow_patterns=["*UD-Q4_K_XL*.gguf"],local_dir=work/"model",token=False))
with socket.socket() as s:
    s.bind(("127.0.0.1",0))
    port=s.getsockname()[1]
url=f"http://127.0.0.1:{port}"
log=work/"llama.log"
with log.open("w") as f:
    proc=subprocess.Popen([str(server),"-m",str(next(model.rglob("*.gguf"))),"-c","8192","-np","1","-lv","4","-ngl","999","--port",str(port),"--jinja","--alias","local"],env=env,stdout=f,stderr=subprocess.STDOUT,preexec_fn=os.setsid)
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
        rows=[]
        assert len({x["id"] for x in cases})==48
        for case in cases:
            params=dict(model="local",messages=case["messages"],temperature=0,seed=3407,max_tokens=96,
                chat_template_kwargs={"enable_thinking":False},stream=False)
            req=Request(url+"/v1/chat/completions",data=json.dumps(params).encode(),headers={"Content-Type":"application/json"})
            try:
                with urlopen(req,timeout=120) as r:body=json.load(r)
                choice=body["choices"][0]
                msg=choice["message"]
                out=dict(id=case["id"],expected=case["expected"],answer=msg.get("content") or "",
                    reasoning_chars=len(msg.get("reasoning_content") or ""),stop=choice["finish_reason"],
                    prompt=body["usage"]["prompt_tokens"],output=body["usage"]["completion_tokens"])
            except HTTPError as e:out=dict(id=case["id"],error=e.read()[:350].decode(errors="replace"))
            rows.append(out)
            print("HOP",json.dumps(out),flush=True)
            Path(args.out).write_text(json.dumps(dict(devices=devices,inputs=len(cases),gpu=gpu,rows=rows)))
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        print(log.read_text(errors="replace")[-1300:])
