#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hotcap_amd.py STUDIO_BACKEND LLAMA_SERVER MODEL rocm|vulkan real|filled OUT.json: the launch that this Studio plans on this Windows PC with an AMD GPU. Nothing starts: command and environment are caught where Studio would start llama-server.
real = everything as it is. filled = Studio is told that the GPU is a separate card and that other programs use all but 307 MiB of it (the case of unsloth issue 28094 with an RX 7900 XTX); size and free memory by the driver stay real, as AMD's driver does not show other programs. With ROCm this integrated GPU has two sizes, 78,631 MiB for Studio and 100,575 for llama.cpp; a separate card has one, so Studio is given llama.cpp's."""
import inspect, json, logging, os, re, subprocess as sp, sys, time
be, server, model, kind, case, out = sys.argv[1:7]; REH = os.environ.get("HOT_REHEARSAL"); t0 = time.time(); TAG = "b13729-mix-8561dd4"
p = os.path.join(os.path.dirname(server), "UNSLOTH_PREBUILT_INFO.json")
if not os.path.exists(p):   # what Studio's installer writes beside the program
    d = dict(requested_tag="latest", tag=TAG.split("-")[0], release_tag=TAG, published_repo="unslothai/llama.cpp", asset="app-%s-windows-x64-%s.zip" % (TAG, "rocm-gfx1151" if kind == "rocm" else "vulkan"), force_cpu=False, llama_backend=None, backend=kind, backend_request="auto", source="published", binary_repo="unslothai/llama.cpp", binary_release_tag=TAG)
    if kind == "rocm": d.update(rocm_gfx="gfx1151")
    json.dump(d, open(p, "w", encoding="utf-8"), indent=1)
home = out[:-5] + "_home"; os.makedirs(home, exist_ok=True)
for k in [k for k in os.environ if k.startswith(("LLAMA_", "UNSLOTH_", "HF_", "HUGGING", "GGML_"))]: os.environ.pop(k)
os.environ.update(UNSLOTH_HOME=home, UNSLOTH_STUDIO_HOME=os.path.join(home, "studio"), LLAMA_SERVER_PATH=server, UNSLOTH_DISABLE_AUTO_UPDATES="1", HF_HOME=os.path.join(home, "hf"), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.path.insert(0, be); logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=open(os.path.join(home, "studio.log"), "w", encoding="utf-8"))
from core.inference import llama_cpp as L  # noqa: E402
assert os.path.realpath(L.__file__).startswith(os.path.realpath(be)), L.__file__
import utils.hardware.hardware as hw  # noqa: E402
B = L.LlamaCppBackend; MIB = 1 << 20; seen = {}
if REH:   # rehearsal on Linux: one imitated Radeon 8060S
    exec(open(os.environ["HOT_REHEARSAL"], encoding="utf-8").read())
drv = None
if case == "filled":
    if kind == "rocm":
        o = sp.run([server, "--list-devices"], capture_output=True, text=True, errors="replace", timeout=60, env=dict(os.environ, PATH=os.path.dirname(server) + os.pathsep + os.environ["PATH"])); m = re.search(r"ROCm0\s*:.*\((\d+) MiB, (\d+) MiB free\)", o.stdout + o.stderr); drv = (int(m[1]), int(m[2])) if m else None; seen["llama_cpp_mib"] = drv
        if not drv and not REH: sys.exit("no ROCm0 in --list-devices: " + (o.stdout + o.stderr)[-600:])
    vk = B._run_vulkan_probe; B._run_vulkan_probe = staticmethod(lambda *a, **k: [dict(r, is_igpu=False, type_known=True) for r in vk(*a, **k)])
    def total():
        if drv: return drv[0]
        if kind == "vulkan": return int(vk(server)[0]["total_mib"])
        import torch
        return torch.cuda.get_device_properties(0).total_memory // MIB
    def used(luid, names=("Dedicated Usage", "Shared Usage")): seen["others_mib"] = total() - 307; return seen["others_mib"] * MIB
    hw._windows_amd_adapter_records_by_luid = lambda *a, **k: {0xB: {"name": "AMD Radeon", "dedicated_memory_bytes": total() * MIB, "shared_memory_bytes": 0}}; hw._rocm_windows_adapter_memory_bytes = used
    B._rocm_plans_as_apu = staticmethod(lambda *a, **k: False); B._rocm_unified_memory_gpu_ids = staticmethod(lambda *a, **k: set()); B._igpu_dedicated_memory_bytes = staticmethod(lambda *a, **k: total() * MIB)
B._wait_for_health = lambda self, *x, **k: True; B._record_server_pid = classmethod(lambda cls, *x: None); B._clear_server_pid = classmethod(lambda cls, *x: None); caught = {}; P0 = sp.Popen
class Plan(P0):
    def __init__(s, args, *a, **kw):
        if isinstance(args, (list, tuple)) and os.path.basename(str(args[0])).lower() in ("llama-server", "llama-server.exe") and ("-m" in args or "--model" in args): e = kw.get("env") or {}; caught.update(argv=[str(x) for x in args], env={k: v for k, v in e.items() if os.environ.get(k) != v}); raise SystemExit(0)
        super().__init__(args, *a, **kw)
sp.Popen = Plan; L.subprocess.Popen = Plan; net = B._net_of_windows_amd_others
def watch(self, rows, *a, **k):
    if drv: rows = [(x[0], drv[1], drv[0]) for x in rows]
    r = net(self, rows, *a, **k); seen.setdefault("rows", []).append([list(map(list, rows)), list(map(list, r[0])), r[1]]); return r
B._net_of_windows_amd_others = watch
from routes import inference as RI  # noqa: E402
from models.inference import LoadRequest  # noqa: E402
from utils.models.model_config import ModelConfig  # noqa: E402
req = LoadRequest(model_path=model, max_seq_length=0); kw = dict(model_id=model, hf_token=None, owner_session=True, require_llama_server=True); sig = inspect.signature(ModelConfig.from_identifier).parameters; cfg = ModelConfig.from_identifier(**{k: v for k, v in kw.items() if k in sig})
class Pl: requested_gpu_ids = None; resolved_gpu_ids = None; gpu_ids_are_vulkan_ordinals = False; diffusion_kind = False
n = RI._resolve_parallel_slots(req, None); n = 4 if req.n_parallel is None else n; sig = inspect.signature(RI._resolve_gguf_load_intent).parameters; kw = dict(native_grant_backed=False, chat_template_override=None, extra_args=None, placement=Pl(), n_parallel=n, n_parallel_from_default=True); intent = RI._resolve_gguf_load_intent(cfg, req, **{k: v for k, v in kw.items() if k in sig}); err = None; b = B()
if REH: sys.platform = "win32"
try: b.load_model(intent)
except SystemExit: pass
except Exception as e: import traceback; err = traceback.format_exc()[-1500:]  # noqa: BLE001,E702
json.dump(dict(kind=kind, case=case, err=err, argv=caught.get("argv"), env=caught.get("env"), warning=getattr(b, "_last_load_warning", None), seen=seen, studio=L.__file__, plan_s=round(time.time() - t0, 1)), open(out, "w", encoding="utf-8"), indent=1)
