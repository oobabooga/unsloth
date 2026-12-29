#!/usr/bin/env python3
"""Cancel a model load while its weights go onto the card: seconds until Studio is free again. Real load of a Z-Image sized pipeline with made-up weights."""
import argparse, json, os, shutil, sys, tempfile, threading, time, traceback
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--small", action = "store_true"); p.add_argument("--repeat", action = "store_true")
a, _ = p.parse_known_args(); out = Path(a.out).resolve()
REPEAT = a.repeat; shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r37c_model"; tmp = Path(tempfile.mkdtemp(prefix = "r37c_"))
os.environ.update(UNSLOTH_STUDIO_HOME = str(tmp / "home"), HF_HUB_OFFLINE = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", **{k: str(tmp / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
be = Path(a.checkout) / "studio" / "backend"; sys.path[:0] = [str(be), str(be / "tests")]
r = {"state": a.state, "runs": []}
save = lambda: out.write_text(json.dumps({k: v for k, v in r.items() if k != "backend"}, indent = 1, default = str), encoding = "utf-8")


def model(root):
    import diffusers, torch
    from transformers import Qwen3Config, Qwen3Model
    try: import pytest
    except ImportError:
        from unittest.mock import MagicMock
        sys.modules["pytest"] = MagicMock()  # only the tokenizer of that file is used
    from test_diffusion_zimage_text_length import _tokenizer
    big = dict(dim = 3840, n_layers = 30, n_refiner_layers = 2, n_heads = 30, n_kv_heads = 30, cap_feat_dim = 2560) if not a.small else dict(dim = 256, n_layers = 2, n_refiner_layers = 1, n_heads = 2, n_kv_heads = 2, cap_feat_dim = 64)
    text = dict(hidden_size = 2560, intermediate_size = 9728, num_hidden_layers = 36, num_attention_heads = 32, num_key_value_heads = 8, head_dim = 128, vocab_size = 151936) if not a.small else dict(hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 2, head_dim = 32, vocab_size = 64)
    with torch.device("meta"):
        net = diffusers.ZImageTransformer2DModel(all_patch_size = (2,), all_f_patch_size = (1,), in_channels = 16, axes_dims = [32, 48, 48] if not a.small else [32, 48, 48], axes_lens = [1536, 512, 512], **big); te = Qwen3Model(Qwen3Config(max_position_embeddings = 40960, **text))
    block = torch.randn(1 << 24).mul_(0.02).to(torch.bfloat16)
    def fill(m):
        for sub in m.modules():
            for n, q in list(sub._parameters.items()):
                if q is not None: sub._parameters[n] = torch.nn.Parameter(block.repeat(q.numel() // block.numel() + 1)[: q.numel()].clone().view(q.shape), requires_grad = False)
            for n, q in list(sub._buffers.items()):
                if q is not None and q.is_meta: sub._buffers[n] = torch.zeros(q.shape, dtype = q.dtype)
        return m
    vae = diffusers.AutoencoderKL(down_block_types = ["DownEncoderBlock2D"] * 4, up_block_types = ["UpDecoderBlock2D"] * 4, block_out_channels = [128, 256, 512, 512], layers_per_block = 2, latent_channels = 16, shift_factor = 0.1159, scaling_factor = 0.3611).to(torch.bfloat16)
    diffusers.ZImagePipeline(diffusers.FlowMatchEulerDiscreteScheduler(), vae, fill(te), _tokenizer(), fill(net)).save_pretrained(root)


def run(name, cancel_after):
    import torch
    from core.inference import diffusion as d
    x = {"name": name}; r["runs"].append(x); b = r["backend"]; mem = lambda: torch.cuda.memory_reserved() >> 20
    x["reserved_before"] = mem(); t0 = time.perf_counter()
    b.begin_load(str(shared / "Z-Image-Turbo"), family_override = "z-image", local_files_only = True, transformer_quant = "none", text_encoder_quant = "none", memory_mode = "speed" if os.environ.get("R37C_SPEED") else None)
    seen = None; peak = 0
    while time.perf_counter() - t0 < 600:
        now = torch.cuda.memory_allocated() >> 20; peak = max(peak, now)
        if seen is None and now > (1 if a.small else 256): seen = time.perf_counter(); x["to_first_copy_s"] = round(seen - t0, 2)
        if cancel_after is not None and seen is not None and time.perf_counter() - seen >= cancel_after:
            x["at_cancel_mib"] = now; t = time.perf_counter(); b.unload(); x["cancel_s"] = round(time.perf_counter() - t, 3); break
        s = b.status()
        if s.get("loaded"): x.update(loaded = True, load_s = round(time.perf_counter() - t0, 2), copy_s = round(time.perf_counter() - (seen or t0), 2), offload = b._state.offload_policy, device = str(b._state.device), allocated = torch.cuda.memory_allocated() >> 20); break
        if b._loading is not None and b._loading.error: x["error"] = str(b._loading.error)[-600:]; break
        time.sleep(0.02)
    if "cancel_s" not in x: b.unload()
    time.sleep(1); x["peak_seen_mib"] = peak; x["status_after"] = {k: v for k, v in b.status().items() if k in ("loaded", "loading", "error", "phase")}
    x["allocated_after"], x["reserved_after"] = torch.cuda.memory_allocated() >> 20, mem(); x["threads_after"] = [t.name for t in threading.enumerate() if "upload" in t.name]
    print(json.dumps(x, default = str), flush = True); save()


try:
    import torch, unsloth, diffusers
    r["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, disk_free_gb = shutil.disk_usage(shared.parent).free >> 30)
except Exception: r["env_error"] = traceback.format_exc()[-1500:]
try:
    t = time.time(); import core.inference.diffusion as dd
    if not (shared / "done").exists(): shutil.rmtree(shared, ignore_errors = True); model(shared / "Z-Image-Turbo"); (shared / "done").write_text("ok")
    r["model_gib"] = round(sum(f.stat().st_size for f in shared.rglob("*.safetensors")) / 2**30, 2); r["build_s"] = round(time.time() - t)
    backend = dd.DiffusionBackend(); r["backend"] = backend
    plan = [("whole load", None), ("whole load", None), *((f"cancel {i}", 1.0) for i in (1, 2, 3)), *((f"early cancel {i}", 0.2) for i in (1, 2, 3)), ("whole load after", None)]
    # is card memory kept after an unload that follows the load at once? the same number of times with and without a cancel before it
    if os.environ.get("R37C_PLAN") or REPEAT: plan = [("whole load", None), ("whole load", None)] + [q for i in range(8) for q in ((f"cancel {i}", 0.2), (f"whole load after {i}", None))] + [(f"whole load plain {i}", None) for i in range(8)]
    for name, after in plan: run(name, after)
except Exception: r["error"] = traceback.format_exc()[-2500:]
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
r.pop("backend", None); save(); print(json.dumps(r, default = str)[:6000], flush = True)
