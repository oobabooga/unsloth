#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""cap209ci.py --studio BACKEND --bin LLAMA_SERVER --model SHARD1 --label L --out-json F [--env K=V ...] [--fake-apu JSON]

o1 r159, QUEUE_VERIFY row 209 (g15 r26 26d, UNSLOTH_LINUX_ROCM_APU_SPILL): one plan-only Studio GGUF load on THIS host, the way
Studio's own route plans it (_resolve_gguf_load_intent -> LlamaCppBackend.load_model), with the real llama-server binary
answering Studio's --help / --version / --list-devices probes, real ROCm torch (unless notorch/ is on PYTHONPATH: chat-only
install), real /proc/meminfo and /sys/class/drm. The llama-server argv + child env are caught at subprocess.Popen; nothing serves.
Based on o1 r151 cap184.py (itself o1 r149 studio_cap.py).

Records: argv, env, the Studio log lines that decide the plan ("Load mode:", "carve-out spill", "GPUs free", ubatch), the
probe values Studio saw (torch total / free, unified ids, carve-out sysfs, MemTotal / MemAvailable), whether the switch
module code is present (patched tree), and the planner's fallback warning ("GPU selection failed" = unpriced plan).
--fake-apu (dry runs ONLY; the CI job never passes it): fake a gfx1151 ROCm torch + RAM figures on a host without one."""
import argparse, dataclasses, inspect, json, logging, os, shlex, sys, time

ap = argparse.ArgumentParser()
for k in ("--studio", "--bin", "--model", "--label", "--out-json"):
    ap.add_argument(k, required=True)
ap.add_argument("--ctx", type=int, default=0)
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--fake-apu", default=None)
a = ap.parse_args()
T0 = time.time()

torch_rec = {}
try:
    import torch  # noqa: F401
    torch_rec["import_torch"] = "IMPORTED %s hip=%s" % (getattr(torch, "__version__", "?"), getattr(torch.version, "hip", None))
except Exception as e:  # noqa: BLE001
    torch_rec["import_torch"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    torch = None

fake = json.loads(a.fake_apu) if a.fake_apu else None
if fake:
    # DRY RUN ONLY: a gfx1151 APU as ROCm torch reports it, plus psutil RAM figures.
    MIB = 1 << 20

    class _P:
        name = "AMD Radeon 8060S Graphics"; gcnArchName = "gfx1151:xnack-"; total_memory = fake["hip_total_mib"] * MIB
        major, minor, multi_processor_count, is_integrated = 11, 5, 20, 1
        uuid = "f4ce0000-0000-0000-0000-000000000000"
    for fn, v in ({} if torch is None else dict(is_available=lambda: True, device_count=lambda: 1, get_device_properties=lambda *x, **k: _P(),
                      mem_get_info=lambda *x, **k: (fake["hip_free_mib"] * MIB, fake["hip_total_mib"] * MIB),
                      get_device_name=lambda *x, **k: _P.name, get_device_capability=lambda *x, **k: (11, 5), init=lambda: None,
                      is_initialized=lambda: False, synchronize=lambda *x, **k: None, empty_cache=lambda: None,
                      current_device=lambda: 0, memory_allocated=lambda *x, **k: 0, memory_reserved=lambda *x, **k: 0)).items():
        setattr(torch.cuda, fn, v)
    if torch is not None:
        torch.version.hip = "7.2.0"  # notorch on PYTHONPATH (chat-only emulation) leaves torch absent: only RAM is faked
    import collections
    import psutil
    vm = collections.namedtuple("svmem", "total available percent used free active inactive buffers cached shared slab")
    ram, av = fake["mem_total_mib"] * MIB, fake["mem_avail_mib"] * MIB
    psutil.virtual_memory = lambda: vm(ram, av, 100.0 * (1 - av / ram), ram - av, av, 0, 0, 0, 0, 0, 0)

home = os.path.join(os.path.dirname(os.path.abspath(a.out_json)), "studio_home", a.label)
os.makedirs(home, exist_ok=True)
for k in [k for k in os.environ if k.startswith(("LLAMA_ARG_", "UNSLOTH_", "HF_", "HUGGING", "GGML_"))]:
    os.environ.pop(k)
os.environ.update({"UNSLOTH_HOME": home, "UNSLOTH_STUDIO_HOME": f"{home}/studio", "LLAMA_SERVER_PATH": a.bin,
                   "UNSLOTH_DISABLE_AUTO_UPDATES": "1", "HF_HOME": f"{home}/hf", "HF_HUB_OFFLINE": "1",
                   "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"})
for kv in a.env:
    k, v = kv.split("=", 1)
    os.environ[k] = v
sys.path.insert(0, a.studio)
slog = f"{home}/studio.log"
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=open(slog, "w", encoding="utf-8"))
from core.inference import llama_cpp as L  # noqa: E402
import subprocess as _sp  # noqa: E402

# Studio's backend logger may not propagate to the root logger: mirror info / warning into the capture log.
_cap = logging.getLogger("cap209")
for lvl in ("info", "warning"):
    _orig = getattr(L.logger, lvl)

    def _mk(orig, lvl):
        def f(msg, *x, **k):
            try:
                getattr(_cap, lvl)("%s", (str(msg) % x) if x else str(msg))
            except Exception:  # noqa: BLE001
                pass
            return orig(msg, *x, **k)
        return f
    setattr(L.logger, lvl, _mk(_orig, lvl))
if fake:
    L.LlamaCppBackend._linux_apu_carve_out_free_mib = staticmethod(lambda *x, **k: fake.get("carve_free_mib"))

B = L.LlamaCppBackend
B._wait_for_health = lambda self, *x, **k: True
B._record_server_pid = classmethod(lambda cls, *x: None)
B._clear_server_pid = classmethod(lambda cls, *x: None)
caught, probes = {}, []
_Popen = _sp.Popen


class _PlanOnly(_Popen):
    def __init__(self, args, *pa, **kw):
        if isinstance(args, (list, tuple)) and os.path.basename(str(args[0])).lower() in ("llama-server", "llama-server.exe"):
            if "-m" in args or "--model" in args:
                caught["argv"] = [str(x) for x in args]
                env = kw.get("env") or {}
                caught["env_added"] = {k: v for k, v in env.items() if os.environ.get(k) != v}
                caught["env_removed"] = sorted(k for k in os.environ if k not in env)
                raise SystemExit(0)
            probes.append(" ".join(str(x) for x in args[1:])[:200])
        super().__init__(args, *pa, **kw)


_sp.Popen = _PlanOnly
L.subprocess.Popen = _PlanOnly
from routes import inference as RI  # noqa: E402
from models.inference import LoadRequest  # noqa: E402
from utils.models.model_config import ModelConfig  # noqa: E402

request = LoadRequest(model_path=a.model, max_seq_length=a.ctx)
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
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc(); err = repr(e)[:600]; ok = False


def _try(fn):
    try:
        v = fn()
        return sorted(v) if isinstance(v, set) else v
    except Exception as e:  # noqa: BLE001
        return "error " + repr(e)[:160]


seen = {"unified_ids": _try(B._rocm_unified_memory_gpu_ids), "pool_mib": _try(lambda: B._rocm_selected_pool_mib(None)),
        "carve_free_mib": _try(B._linux_apu_carve_out_free_mib), "mem_avail_mib": _try(B._available_system_memory_mib),
        "mem_total_mib": _try(B._host_memory_capacity_mib), "managed_requested": _try(B._managed_allocation_requested),
        "host_torch_is_rocm": _try(B._host_torch_is_rocm)}
if torch is not None and not fake:
    try:
        if torch.cuda.is_available():
            f_, t_ = torch.cuda.mem_get_info(0)
            pr = torch.cuda.get_device_properties(0)
            seen["torch_mem_get_info_mib"] = [f_ >> 20, t_ >> 20]
            seen["torch_props"] = {"name": pr.name, "gcnArchName": getattr(pr, "gcnArchName", None),
                                   "total_mib": pr.total_memory >> 20, "is_integrated": getattr(pr, "is_integrated", None)}
    except Exception as e:  # noqa: BLE001
        seen["torch_mem_get_info_mib"] = "error " + repr(e)[:160]
lines = [ln.rstrip() for ln in open(slog, encoding="utf-8", errors="replace")]
KEYS = ("Load mode", "carve-out spill", "GPUs free", "ubatch", "GPU selection failed", "unified-memory APU", "could not enumerate",
        "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "Context auto", "keeping mmap")
plan_lines = [ln for ln in lines if any(k in ln for k in KEYS)][:80]


def _s(v):
    return v if isinstance(v, (int, float, bool, type(None), str, list, dict)) else str(v)


argv = caught.get("argv") or []
lm = argv[argv.index("--load-mode") + 1] if "--load-mode" in argv else None
row = dict(label=a.label, model=a.model, ctx=a.ctx, ok=str(ok), err=err, argv=argv, env_added=caught.get("env_added"),
           env_removed=caught.get("env_removed"), load_mode=lm, switch_env=os.environ.get("UNSLOTH_LINUX_ROCM_APU_SPILL"),
           patched_tree=("UNSLOTH_LINUX_ROCM_APU_SPILL" in open(L.__file__, encoding="utf-8").read()),
           fix_tree=("o1 r159 fix" in open(L.__file__, encoding="utf-8").read()), studio_file=L.__file__,
           torch=torch_rec, seen=seen, fake_apu=bool(fake), llama_server_probes=probes, plan_lines=plan_lines,
           engaged_lines=[ln for ln in plan_lines if "carve-out spill" in ln],
           unpriced=any("GPU selection failed" in ln for ln in lines), wall_s=round(time.time() - T0, 1),
           intent={f.name: _s(getattr(intent, f.name)) for f in dataclasses.fields(intent) if f.name != "hf_token"})
json.dump(row, open(a.out_json, "w", encoding="utf-8"), indent=1)
print("[cap209]", a.label, ok, err or "", "load_mode=%s" % lm, "engaged=%d" % len(row["engaged_lines"]),
      "unpriced=%s" % row["unpriced"], shlex.join(argv), flush=True)
