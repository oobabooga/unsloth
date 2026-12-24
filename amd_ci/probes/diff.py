"""Studio's image processes: diffusers NF4 / LLM.int8 without `import unsloth`. python diff.py ARM OUT CORE_DIR"""
import json, os, sys, time
arm, out, core = sys.argv[1:4]; R = {"scenario": "diffusers", "arm": arm}
if arm == "win":  # Studio's own helper, no switch set
    sys.path[:0] = [core, core + "/studio/backend"]
    try:
        from utils.bnb_stand_in import install_bnb_stand_in
        R["helper"] = install_bnb_stand_in()
    except ImportError: R["helper"] = "absent"
elif arm != "real":
    os.environ.update(UNSLOTH_BNB_SHIM = "1", UNSLOTH_BNB_SHIM_INT8 = "1", UNSLOTH_BNB_SHIM_LIGHT = "1", UNSLOTH_BNB_SHIM_QUIET = "1")
    import importlib.util as u
    s = u.spec_from_file_location("_unsloth_bnb_shim_standalone", core + "/unsloth/bnb_shim/__init__.py"); m = u.module_from_spec(s); s.loader.exec_module(m); assert m.install()
import torch, diffusers, bitsandbytes as bnb
from diffusers import FluxTransformer2DModel, BitsAndBytesConfig
dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = torch.float16 if dev == "cuda" and not torch.cuda.is_bf16_supported(including_emulation = False) else torch.bfloat16
R["env"] = dict(diffusers = diffusers.__version__, bnb = bnb.__version__, torch = torch.__version__, dev = dev, dt = str(dt)); R["shim"] = bool(getattr(bnb, "__unsloth_shim__", False)); assert R["shim"] == (arm != "real")
if arm == "real" and dev == "cuda":
    from bitsandbytes.cextension import lib
    R["native"] = [type(lib).__name__, str(getattr(getattr(lib, "_lib", None), "_name", "")), str(getattr(lib, "error_msg", ""))[:600]]
    if "Mock" in R["native"][0] or not R["native"][1]: R["VOID"] = "the installed package cannot run here"; json.dump(R, open(out, "w"), indent = 1); print("RESULT VOID", json.dumps(R)[:1500], flush = True); sys.exit(3)
torch.manual_seed(0); path = out + "_flux"
big = dict(attention_head_dim = 128, num_attention_heads = 16, joint_attention_dim = 1024, pooled_projection_dim = 256, axes_dims_rope = (16, 56, 56), num_layers = 2, num_single_layers = 4, in_channels = 64, patch_size = 1, guidance_embeds = False) if dev == "cuda" else dict(attention_head_dim = 16, num_attention_heads = 4, joint_attention_dim = 32, pooled_projection_dim = 32, axes_dims_rope = (4, 4, 8), num_layers = 1, num_single_layers = 1, in_channels = 16, patch_size = 1, guidance_embeds = False)
FluxTransformer2DModel(**big).to(dt).save_pretrained(path, max_shard_size = "500MB")
def inputs():
    g = torch.Generator().manual_seed(1); n, t = 256, 32
    return dict(hidden_states = torch.randn(1, n, big["in_channels"], generator = g).to(dev, dt), encoder_hidden_states = torch.randn(1, t, big["joint_attention_dim"], generator = g).to(dev, dt), pooled_projections = torch.randn(1, big["pooled_projection_dim"], generator = g).to(dev, dt), timestep = torch.tensor([0.5]).to(dev, dt), img_ids = torch.zeros(n, 3, device = dev), txt_ids = torch.zeros(t, 3, device = dev), return_dict = False)
from peft import LoraConfig
for bits in (4, 8):
    torch.manual_seed(5)
    q = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = dt, bnb_4bit_use_double_quant = True) if bits == 4 else BitsAndBytesConfig(load_in_8bit = True)
    t = time.time(); m = FluxTransformer2DModel.from_pretrained(path, quantization_config = q, torch_dtype = dt, device_map = {"": dev}); r = R[f"b{bits}"] = {"load_s": time.time() - t}
    r["kinds"] = sorted({type(x).__module__.split(".")[0] + "." + type(x).__name__ for x in m.modules() if "inear" in type(x).__name__})
    with torch.no_grad(): y = m(**inputs())[0].float().cpu()
    torch.save(y, out + f".b{bits}.pt"); r["y"] = [float(y.sum()), float(y.norm())]
    m.save_pretrained(out + f"_q{bits}"); m2 = FluxTransformer2DModel.from_pretrained(out + f"_q{bits}", torch_dtype = dt, device_map = {"": dev})
    with torch.no_grad(): r["reload_equal"] = bool(torch.equal(m2(**inputs())[0].float().cpu(), y))
    del m2; m.requires_grad_(False); m.add_adapter(LoraConfig(r = 4, target_modules = ["to_q", "to_v"])); ps = [p for p in m.parameters() if p.requires_grad]
    for p in ps: p.data = p.data.float()
    o = bnb.optim.AdamW8bit(ps, lr = 1e-3); L = []; T = []
    for i in range(9):
        t = time.time()
        with torch.autocast(dev, dtype = dt): l = (m(**inputs())[0].float() - 0.3).square().mean()
        l.backward(); o.step(); o.zero_grad(); L.append(l.item()); T.append(time.time() - t)
    r["losses"] = L; r["step_s"] = sorted(T)[4]
    if bits == 4 and dev == "cuda" and torch.version.hip is None:  # Studio compiles nf4 bases on NVIDIA from 200 steps on
        with torch.no_grad(), torch.autocast(dev, dtype = dt): e = m(**inputs())[0].float()
        m.compile_repeated_blocks(fullgraph = False, dynamic = True); T = []
        for i in range(6):
            t = time.time()
            with torch.autocast(dev, dtype = dt): y2 = m(**inputs())[0].float()
            (y2 - 0.3).square().mean().backward(); torch.cuda.synchronize(); T.append(time.time() - t)
        r["compiled_rel"] = float((y2.detach() - e).norm() / e.norm()); r["compiled_step_s"] = min(T)
    del m
H = next((v for k, v in sys.modules.items() if k.endswith(".nf4_rows_hip")), None); R["hip_calls"] = H and H.STATS["calls"]; R["hip_failed"] = H and [str(e)[:300] for e in H._FAILED]
R["unsloth_imported"] = "unsloth" in sys.modules
from importlib import import_module
if arm != "real":
    Q = import_module("bitsandbytes._quantize"); R["triton"] = Q._TRITON; R["light_kernels"] = sorted(k for k in sys.modules if k.startswith("_unsloth_bnb_shim_light."))
R["ok"] = True; json.dump(R, open(out, "w"), indent = 1); print("RESULT", json.dumps(R)[:1800])
