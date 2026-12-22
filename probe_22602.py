"""Price unsloth/flux-3-image-klein-FP8 on this device the way Unsloth Studio's fit check does.

Usage: python probe_22602.py <studio/backend dir> <cache dir> [--build]
--build: ask the loader's own download_plan which files this device would fetch, then write them
as sparse files (real sizes) into a fresh HF cache at <cache dir>. Without it, reuse that cache.
Then prints media_load_need_mib for: AUTO (the default), dense TE ("none"), and the full repo shape.
"""
import json, os, sys, shutil
from pathlib import Path
from types import SimpleNamespace

backend, cache = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
cache.mkdir(parents = True, exist_ok = True)
build = "--build" in sys.argv
REPO = "unsloth/flux-3-image-klein-FP8"
sys.path.insert(0, str(backend))
os.chdir(backend)

from huggingface_hub import HfApi
api = HfApi()
info = api.model_info(REPO, files_metadata = True)
sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
sha = info.sha

def write_cache(root: Path, files):
    if root.exists():
        shutil.rmtree(root)
    snap = root / ("models--" + REPO.replace("/", "--")) / "snapshots" / sha
    (root / ("models--" + REPO.replace("/", "--")) / "refs").mkdir(parents = True, exist_ok = True)
    (root / ("models--" + REPO.replace("/", "--")) / "refs" / "main").write_text(sha)
    for rel in files:
        p = snap / rel
        p.parent.mkdir(parents = True, exist_ok = True)
        size = sizes.get(rel, 0)
        if rel.endswith((".json", ".txt", ".jinja")) or size < 64 * 1024 * 1024:
            # small files carry real content (configs are parsed)
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(REPO, rel, cache_dir = str(cache / "_real"))
            shutil.copyfile(src, p)
        else:
            with open(p, "wb") as f:
                f.truncate(size)
    return snap

import torch
print("torch", torch.__version__, "hip", getattr(torch.version, "hip", None), "cuda", torch.version.cuda)
if torch.cuda.is_available():
    pr = torch.cuda.get_device_properties(0)
    print("device", pr.name, getattr(pr, "gcnArchName", ""), f"{pr.total_memory/2**30:.1f} GiB")
from core.inference.diffusion_device import resolve_diffusion_device_target
print("target", resolve_diffusion_device_target())

shapes = {}
if build:
    from core.inference.diffusion import DiffusionBackend
    plan_files = {}
    for label, teq in (("auto", None), ("dense_te", "none")):
        plan = DiffusionBackend.download_plan(DiffusionBackend.__new__(DiffusionBackend), REPO, model_kind = "pipeline", text_encoder_quant = teq) \
            if False else DiffusionBackend().download_plan(REPO, model_kind = "pipeline", text_encoder_quant = teq)
        files = sorted({f for e in plan.get("entries", []) if e.get("repo_id", REPO) == REPO for f in (e.get("files") or [e.get("filename")]) if f})
        others = [(e.get("repo_id"), e.get("files") or e.get("filename")) for e in plan.get("entries", []) if e.get("repo_id", REPO) != REPO]
        print(f"download_plan[{label}] {REPO} files:", json.dumps(files, indent = 1))
        if others:
            print(f"download_plan[{label}] other repos:", others)
        plan_files[label] = files
    json.dump(plan_files, open(cache.parent / "plan_files.json", "w"), indent = 1)
plan_files = json.load(open(cache.parent / "plan_files.json"))

from core.inference import gpu_arbiter as arb
from core.inference import gpu_residency as gr

def price(label, files, teq):
    root = cache / label
    write_cache(root, files)
    os.environ["HF_HUB_CACHE"] = str(root)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(root)
    import huggingface_hub.constants as C
    C.HF_HUB_CACHE = str(root)
    try:
        from core.inference import diffusion as D
        if hasattr(D, "hub_cache_dir"):
            D.hub_cache_dir = lambda: str(root)
    except Exception:
        pass
    for fn in ("cache_clear",):
        for obj in vars(gr).values():
            if hasattr(obj, fn):
                try: obj.cache_clear()
                except Exception: pass
    req = SimpleNamespace(model_path = REPO, gguf_filename = None, model_kind = "pipeline", base_repo = None,
                          family_override = None, text_encoder_file = None, vae_file = None,
                          text_encoder_quant = teq, transformer_quant = None, engine = None, loras = None,
                          local_files_only = os.environ.get("PROBE_LFO") == "1")
    try:
        te = gr._planned_root_text_encoder_files(__import__("core.inference.diffusion_families", fromlist=["x"]).detect_family_for_pick(REPO, None, None), req, 0, REPO) if hasattr(gr, "_planned_root_text_encoder_files") else "n/a (base)"
    except Exception as e:
        te = f"err {e}"
    need = gr.media_load_need_mib(arb.DIFFUSION, req, 0)
    from core.inference.diffusion_engine_router import predict_engine
    from core.inference.diffusion_families import detect_family_for_pick
    eng = predict_engine(detect_family_for_pick(REPO, None, None), model_kind = "pipeline", gpu_ordinal = 0, gguf_filename = None)
    print("engine", eng)
    print(f"PRICE {label:<28} teq={teq!s:<5} need={need}  planned_root_te={te}")

price("reporter_auto", plan_files["auto"], None)
price("dense_te_request", plan_files["dense_te"], "none")
price("auto_with_dense_te_cached", sorted(set(plan_files["auto"]) | set(plan_files["dense_te"])), None)
price("dense_te_request_root_only", plan_files["auto"], "none")
# Root int8 only with an AUTO pick, whatever this card's plan prefers: the case where a discrete card may keep bf16.
_root_only = sorted({f for f in plan_files["dense_te"] if not (f.startswith("text_encoder/model-") and f.endswith(".safetensors"))}
                    | {"flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors"})
price("root_int8_only_auto", _root_only, None)
try:
    from core.inference.diffusion_memory import snapshot_device_memory
    from core.inference.diffusion_device import resolve_diffusion_device_target
    print("memory_kind", snapshot_device_memory(resolve_diffusion_device_target()).memory_kind)
except Exception as e:
    print("memory_kind err", e)
