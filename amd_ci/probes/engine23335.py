import argparse,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
parser=argparse.ArgumentParser()
for arg in ("state","checkout","out"):
    parser.add_argument("--"+arg,required=True)
a=parser.parse_args()
backend=Path(a.checkout).resolve()/"studio/backend"
sys.path.insert(0,str(backend))
from core.inference import managed_engine as me
import torch
assert Path(me.__file__).resolve().is_relative_to(backend)
torch.manual_seed(3407)
layer=torch.nn.Linear(32,32).cuda().eval()
x=torch.randn(1,32,device="cuda")
y=layer(x).detach()
obs={"gpu":torch.cuda.get_device_name(),"hip":torch.version.hip,"cases":{}}
with tempfile.TemporaryDirectory() as d:
    cfg=SimpleNamespace(is_local=True,path=d,identifier="test/model",is_vision=False)
    (Path(d)/"chat_template.jinja").write_text("{{ messages }}",encoding="utf-8")
    for name, methods in [("tabbyapi",["bitsandbytes","compressed-tensors","fp8","exl3",None]),
                          ("vllm",["exl3"," ExL3 ",None]),("sglang",["exl3"," ExL3 ",None])]:
        for method in methods:
            data={"model_type":"llama"}
            if method:
                data["quantization_config"]={"quant_method":method}
                if method.startswith(" "): data={"text_config":data}
            (Path(d)/"config.json").write_text(json.dumps(data),encoding="utf-8")
            try:
                options=me.validate_model(cfg,engine=name,gpu_ids=[0])
                result=options.get("model_format") or options.get("quantization") or "plain"
            except ValueError as exc:
                result=str(exc)
            obs["cases"][name+"/"+str(method)]=result
obs["resident"]=torch.equal(layer(x),y) and bool(torch.isfinite(y).all())
Path(a.out).write_text(json.dumps(obs),encoding="utf-8")
