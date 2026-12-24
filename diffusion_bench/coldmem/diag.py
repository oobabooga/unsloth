"""What Studio's memory check sees on this PC for LTX-2.5 (no model is loaded)."""
import json, os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "studio", "backend"))
import torch
P = lambda *a: print("DIAG", *a, flush=True)
P("env", {k: v for k, v in os.environ.items() if "UNSLOTH" in k or k.startswith(("HIP", "HSA", "GPU_", "PYTORCH", "TORCH"))})
P("hip", [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()], torch.__version__)
from utils import hardware as H
H.detect_hardware()
P("trusted", [round(x / 2**30, 2) for x in H.trusted_mem_get_info()])
import core.inference.video as V, core.inference.diffusion_memory as M
from core.inference.diffusion_device import resolve_diffusion_device_target
from core.inference.diffusion_component_sizes import video_components_gb
t = resolve_diffusion_device_target(); m = M.snapshot_device_memory(t); s = M.settled_snapshot_device_memory(t); P("target", t); P("snapshot", m); P("settled", s)
B = "unsloth/LTX-2.5-FP8"; f = V._detect_load_family(B, None, None, None, "pipeline"); P("family", f.name, f.bf16_components_gb, "hub", video_components_gb(f, B, allow_hub=True))
P("override", M._unified_oversize_override(), os.environ.get(M.UNIFIED_OVERSIZE_ENV))
for te in (None, "int8"):
    for q in (None, "int8"):
        p = V._video_seed_plan(f, target=t, scheme=q, memory_mode=None, text_encoder_quant=te, base_repo=B); P("plan te", te, "dit", q or "bf16", p.offload_policy, p.estimates, "REFUSED" if M.unified_memory_shortfall_message(p) else "passes")
P("hosted_read_gb", V._video_hosted_read_dit_gb(f, target=t, transformer_quant="int8", kind="pipeline", native_hosted_planned="int8", source_dir=B))
b = V.VideoBackend()
for te in (None, "int8"):
    P("auto takes int8, te", te, b._unified_auto_int8(f, kind="pipeline", base=B, transformer_quant=None, speed_mode=None, memory_mode=None, text_encoder_quant=te))
if hasattr(V, "_video_unified_int8_first"): P("int8 first", V._video_unified_int8_first(f, t))
import time
if hasattr(H, "rocm_windows_apu_card_bytes"):
    for i in range(4):
        q = time.perf_counter(); c = H.rocm_windows_apu_card_bytes(0); P("card limit GiB", c and [round(x / 2**30, 2) for x in c], "ms", round((time.perf_counter() - q) * 1e3, 1))
