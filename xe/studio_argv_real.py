#!/usr/bin/env python3
"""Real-host variant (Mac, Windows, Linux) (no hardware fakes: real Metal detection, real psutil, real llama-server binary for --help probes; --fakebin = the REAL llama-server path).
Plan-only Studio GGUF load of a LOCAL model path through the real route (_resolve_gguf_load_intent) and
LlamaCppBackend.load_model; the llama-server argv + env are caught at subprocess.Popen, nothing runs.

usage: studio_argv_mac.py --studio <studio/backend> --fakebin <real llama-server path> --model <shard1> [--ctx 0] [--spec auto|mtp|dflash] [--n-max N] --label L --out-json F
"""
import argparse, collections, dataclasses, inspect, json, os, shlex, sys

def _marker(b, tag="b13729-mix-2232914"):
    """12-27: the published archive's UNSLOTH_PREBUILT_INFO.json lacks what Studio's installer writes into it; without binary_repo / binary_release_tag Studio leaves out its 8-bit K/V step on CUDA cards. Written as the installer does."""
    p = os.path.join(os.path.dirname(b), "UNSLOTH_PREBUILT_INFO.json"); t = os.path.join(os.path.dirname(b), "PKG_TAG")
    if os.path.exists(t): tag = open(t).read().strip()   # 12-29: two of our packages in one run
    try: d = json.load(open(p, encoding="utf-8"))
    except Exception: d = {}
    if d.get("binary_repo") or tag not in str(d.get("upstream_tag") or tag): return
    libs = " ".join(os.listdir(os.path.dirname(b))); be = next((v for k, v in (("ggml-cuda", "cuda"), ("ggml-hip", "rocm"), ("ggml-vulkan", "vulkan"), ("ggml-metal", "metal")) if k in libs), "metal" if sys.platform == "darwin" else "cpu")
    d.update(requested_tag="latest", tag=tag.split("-")[0], release_tag=tag, published_repo="unslothai/llama.cpp", asset="app-%s-%s" % (tag, "-".join(str(d.get(k)) for k in ("platform", "bundle_profile") if d.get(k)) or be), force_cpu=False, llama_backend=None, backend=be, backend_request="auto", source="published", binary_repo="unslothai/llama.cpp", binary_release_tag=tag)
    json.dump(d, open(p, "w", encoding="utf-8"), indent=1)


ap = argparse.ArgumentParser()
for k in ("--studio", "--fakebin", "--model", "--label", "--out-json"):
    ap.add_argument(k, required=True)
ap.add_argument("--physical-cores", type=int, default=None)
ap.add_argument("--cpu-quota", type=int, default=None)
ap.add_argument("--ctx", type=int, default=65536)
ap.add_argument("--parallel", type=int, default=None, help="None or 0 = Studio server default (4)")
ap.add_argument("--spec", default="auto")
ap.add_argument("--n-max", type=int, default=None)
ap.add_argument("--kv", default=None, help="K/V type the user picks, e.g. q8_0")
ap.add_argument("--env", action="append", default=[])
a = ap.parse_args(); os.environ.get("NO_MARKER") or _marker(a.fakebin)
home = os.path.join(os.path.dirname(os.path.abspath(a.out_json)), "studio_home", a.label)
os.makedirs(home, exist_ok=True)
flog = f"{home}/probes.log"
open(flog, "w", encoding="utf-8").close()
for k in [k for k in os.environ if k.startswith(("LLAMA_ARG_", "UNSLOTH_", "HF_", "HUGGING", "GGML_"))]:
    os.environ.pop(k)
os.environ.update({
    "UNSLOTH_HOME": home, "UNSLOTH_STUDIO_HOME": f"{home}/studio", "LLAMA_SERVER_PATH": a.fakebin,
    "UNSLOTH_DISABLE_AUTO_UPDATES": "1", "HF_HOME": f"{home}/hf",
    "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
})
for kv in a.env:
    k, v = kv.split("=", 1); os.environ[k] = v
sys.path.insert(0, a.studio)
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=open(f"{home}/studio.log", "w", encoding="utf-8"))
from core.inference import llama_cpp as L
import subprocess as _sp
B = L.LlamaCppBackend
B._wait_for_health = lambda self, *x, **k: True
B._record_server_pid = classmethod(lambda cls, *x: None)
B._clear_server_pid = classmethod(lambda cls, *x: None)
caught = {}
_Popen = _sp.Popen


class _PlanOnly(_Popen):
    def __init__(self, args, *pa, **kw):
        if isinstance(args, (list, tuple)) and os.path.basename(str(args[0])).lower() in ("llama-server", "llama-server.exe") and ("-m" in args or "--model" in args):
            caught["argv"] = [str(x) for x in args]
            env = kw.get("env") or {}
            caught["env_added"] = {k: v for k, v in env.items() if os.environ.get(k) != v}
            caught["env_removed"] = sorted(k for k in os.environ if k not in env)
            raise SystemExit(0)
        super().__init__(args, *pa, **kw)


_sp.Popen = _PlanOnly
L.subprocess.Popen = _PlanOnly
from routes import inference as RI
from models.inference import LoadRequest
from utils.models.model_config import ModelConfig

req_kw = dict(model_path=a.model, max_seq_length=a.ctx)
if a.spec != "auto":
    req_kw["speculative_type"] = a.spec
if a.kv:
    req_kw["cache_type_kv"] = a.kv
if a.parallel:
    req_kw["n_parallel"] = a.parallel
if a.n_max:
    req_kw["spec_draft_n_max"] = a.n_max
request = LoadRequest(**req_kw)
cfg_kw = dict(model_id=a.model, hf_token=None, owner_session=True, require_llama_server=True)
csig = inspect.signature(ModelConfig.from_identifier).parameters
config = ModelConfig.from_identifier(**{k: v for k, v in cfg_kw.items() if k in csig})


class _Pl:
    requested_gpu_ids = None; resolved_gpu_ids = None; gpu_ids_are_vulkan_ordinals = False; diffusion_kind = False


npar = RI._resolve_parallel_slots(request, None)
if request.n_parallel is None:
    npar = 4  # run.py _PARALLEL_DEFAULT_PLAIN -> app.state.llama_parallel_slots
sig = inspect.signature(RI._resolve_gguf_load_intent).parameters
kw = dict(native_grant_backed=False, chat_template_override=None, extra_args=None, placement=_Pl(), n_parallel=npar)
intent = RI._resolve_gguf_load_intent(config, request, **{k: v for k, v in kw.items() if k in sig})
b = B()
err = None
try:
    ok = b.load_model(intent)
except SystemExit:
    ok = "caught"
except Exception as e:
    import traceback
    traceback.print_exc(); err = repr(e)[:600]; ok = False


def _s(v):
    return v if isinstance(v, (int, float, bool, type(None), str)) else str(v)


row = dict(label=a.label, model=a.model, gpu="real host", ctx=a.ctx, parallel=a.parallel, npar_passed=npar, spec=a.spec, ok=str(ok),
           err=err, argv=caught.get("argv"), env_added=caught.get("env_added"), env_removed=caught.get("env_removed"),
           intent={f.name: _s(getattr(intent, f.name)) for f in dataclasses.fields(intent) if f.name != "hf_token"},
           backend={k: _s(getattr(b, k, None)) for k in ("_speculative_type", "_spec_drafter_kind", "_spec_draft_n_max",
                                                         "spec_fallback_reason", "_spec_fallback_reason", "last_load_warning",
                                                         "_n_ctx", "context_length", "n_parallel", "_n_ubatch")},
           probes=[ln.strip() for ln in open(flog, encoding="utf-8")][:80])
json.dump(row, open(a.out_json, "w", encoding="utf-8"), indent=1)
print("[plan]", a.label, ok, err or "", shlex.join(caught.get("argv") or []), flush=True)
