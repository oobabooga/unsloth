#!/usr/bin/env python3
"""The FLUX.2-dev text encoder file with 30 of 40 layers, as Studio loads it, against the full encoder: what the pipeline reads for two prompts."""
import argparse, gc, hashlib, inspect, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r38g"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "encoders": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r38g_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r38g_"))
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
FULL = "unsloth/FLUX.2-dev"
# the sha256 is that of the published file
FILE = ("yushan777/Flux.2-Dev", "mistral_3_small_flux2_bf16.safetensors", "7d79902f60b1")
PROMPTS = ["a red fox in fresh snow, morning light, photo", "a shop window with the words OPEN LATE in neon, rain on the street, a cyclist passing, film still"]
try:
    from huggingface_hub import hf_hub_download, snapshot_download
    small = Path(snapshot_download(FULL, allow_patterns = ["model_index.json", "text_encoder/*.json", "tokenizer/*"], token = False)); f = os.path.realpath(hf_hub_download(FILE[0], FILE[1], token = False)); h = hashlib.sha256()
    with open(f, "rb") as i:
        while b := i.read(1 << 24): h.update(b)
    assert h.hexdigest().startswith(FILE[2]), h.hexdigest(); (W / "te").mkdir(); os.symlink(f, W / "te" / FILE[1]); f = str(W / "te" / FILE[1]); R["files_min"] = mins(); save()
    import torch, unsloth, diffusers, transformers
    import importlib
    # the module that builds an encoder from a picked file
    src = next(x for x in sorted((Path(a.checkout) / "studio/backend/core/inference").glob("diffusion_*.py")) if "\ndef build_text_encoder(" in x.read_text(encoding = "utf-8")); c = importlib.import_module(f"core.inference.{src.stem}")
    R["module_from_checkout"] = os.path.realpath(c.__file__) == os.path.realpath(src); R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, transformers = transformers.__version__, card = torch.cuda.get_device_name(0), free_total_gb = [round(x / 2**30, 1) for x in torch.cuda.mem_get_info()]); print(R["env"], flush = True); save()
    cfg = transformers.AutoConfig.from_pretrained(small / "text_encoder"); cls = transformers.Mistral3ForConditionalGeneration; tok = transformers.AutoProcessor.from_pretrained(small / "tokenizer"); E = {}
    def read(name, m):
        t = time.time(); m = m.eval()
        with torch.inference_mode(): E[name] = [diffusers.Flux2Pipeline._get_mistral_3_small_prompt_embeds(m, tok, p, device = torch.device("cuda")).cpu() for p in PROMPTS]
        R["encoders"][name].update(encode_s = round(time.time() - t, 1), layers = len(m.model.language_model.layers), shape = list(E[name][0].shape), sha = [hashlib.sha256(e.float().numpy().tobytes()).hexdigest()[:16] for e in E[name]]); print(name, R["encoders"][name], flush = True); save()
    x = R["encoders"]["short_file"] = {}; t = time.time(); kw = {"family": "flux.2-dev"} if "family" in inspect.signature(c.build_text_encoder).parameters else {}
    try: m = c.build_text_encoder(f, encoder_cls = cls, config = cfg, dtype = torch.bfloat16, **kw).to("cuda"); x["load_s"] = round(time.time() - t, 1); read("short_file", m); del m
    except c.ComponentFileError as e: x["refused"] = str(e)[:500]; print(x, flush = True)
    save(); gc.collect(); torch.cuda.empty_cache()
    if a.state == "head":
        x = R["encoders"]["full"] = {}; snapshot_download(FULL, allow_patterns = ["text_encoder/*"], token = False, max_workers = 4); R["full_min"] = mins(); save(); t = time.time()
        m = cls.from_pretrained(small / "text_encoder", dtype = torch.bfloat16, device_map = "cuda"); x["load_s"] = round(time.time() - t, 1); read("full", m)
        for n, (s, g) in enumerate(zip(E["short_file"], E["full"])): d = (s.float() - g.float()).abs(); R.setdefault("compare", []).append(dict(prompt = n, equal = bool(torch.equal(s, g)), values = d.numel(), differ = int((d > 0).sum()), max = float(d.max())))
        # what the last output would be with the final norm on it: the check must be able to fail
        with torch.inference_mode(): w = E["full"][0]; k = w.shape[-1] // 3; last = w[..., -k:].to("cuda"); R["norm_would_change_it"] = not torch.equal(m.model.language_model.norm(last).cpu(), last.cpu())
        print(R["compare"], R["norm_would_change_it"], flush = True)
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
