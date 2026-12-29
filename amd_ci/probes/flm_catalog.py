import argparse, json, os, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path)
p.add_argument("--state")
p.add_argument("--out", type=Path)
p.add_argument("--local", type=Path)
a = p.parse_args()
studio = a.checkout.resolve() / "studio"
sys.path[:0] = [str(studio/"backend"), str(studio)]
root = a.out.resolve().parent / "catalog-upgrade"
root.mkdir(parents=True, exist_ok=True)
os.environ.update(FLM_MODEL_PATH=str(root/"flm"), FLM_DISABLE_UPDATE_CHECK="1",
                  UNSLOTH_STUDIO_HOME=str(root/"studio"))
import install_lemonade_prebuilt as inst
from core.inference import flm_host as fh, npu_backend as nb
for mod in (inst, fh, nb):
    assert Path(mod.__file__).resolve().is_relative_to(studio)
if a.local:
    inst.core.release_asset_download_url = lambda repo, tag, asset: (a.local / asset).resolve().as_uri()
sentinel = root / "flm/models/probe.txt"
sentinel.parent.mkdir(parents=True, exist_ok=True)
if a.state == "base":
    sentinel.write_text("kept", encoding="utf-8")
inst.install(root)
marker = inst.flm_dir(root) / inst.FLM_MARKER_NAME
stamp = marker.stat().st_mtime_ns
inst.install(root)
obs = dict(reused=stamp == marker.stat().st_mtime_ns, kept=sentinel.is_file() and
           sentinel.read_text(encoding="utf-8") == "kept", pin=inst.load_pins()["fastflowlm"]["version"])
runtime = fh.Flm(root/"cache")
backend = nb.LemonadeNpuBackend(root=root)
backend._account_local_models = lambda: []
def catalog(rows):
    backend._rows = lambda: rows
    return [m.to_json() for m in backend.catalog()]
tag = "qwen3-reranker:8b"
rr = fh.catalog_row({"name":tag, "label":["reranking"]})
ctrl = fh.catalog_row({"name":"qwen3:0.6b", "label":["reasoning"]})
obs.update(labels=rr["labels"], direct=[m["checkpoint"] for m in catalog([rr,ctrl])],
           lemonade=[m["checkpoint"] for m in catalog([dict(rr,labels=["reranking","chat"]),ctrl])])
if a.local:
    raw = json.loads((runtime.binary.parent/"model_list.json").read_text(encoding="utf-8"))
    rows = [fh.catalog_row(dict(e,name=k+":"+v)) for k,tags in raw["models"].items()
            for v,e in tags.items() if "aie2p" in e.get("supported_platforms",["aie2p"])]
else:
    obs["version"] = backend._flm_version()
    validation = backend._validate()
    obs["validation"] = {k:validation[k] for k in ("ready","problems")}
    rows = runtime.catalog()
models = catalog(rows)
obs.update(count=len(models), checkpoints=[m["checkpoint"] for m in models],
           raw_rerank=[r["labels"] for r in rows if r["checkpoint"]==tag], raw=len(rows))
a.out.with_suffix(".models.json").write_text(json.dumps({"models":models}),encoding="utf-8")
a.out.write_text(json.dumps(obs),encoding="utf-8")
print({k:v for k,v in obs.items() if k!="checkpoints"})
