#!/usr/bin/env python3
"""An image LoRA file is replaced under the same name between two pictures: which file does the next picture use? Tiny random model, real load and render."""
import argparse, json, os, sys, tempfile, time, traceback
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); tmp = Path(tempfile.mkdtemp(prefix = "r37b_"))
os.environ.update(UNSLOTH_STUDIO_HOME = str(tmp / "home"), HF_HUB_OFFLINE = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", **{k: str(tmp / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
be = Path(a.checkout) / "studio" / "backend"; sys.path[:0] = [str(be), str(be / "tests")]
r = {"state": a.state, "cases": {}}
save = lambda: out.write_text(json.dumps(r, indent = 1, default = str), encoding = "utf-8")


def model(root, dim):
    import diffusers, torch
    from transformers import Qwen3Config, Qwen3Model
    try: import pytest
    except ImportError:
        from unittest.mock import MagicMock
        sys.modules["pytest"] = MagicMock()  # only the tokenizer of that file is used
    from test_diffusion_zimage_text_length import _tokenizer
    torch.manual_seed(42)
    net = diffusers.ZImageTransformer2DModel(all_patch_size = (2,), all_f_patch_size = (1,), in_channels = 16, dim = dim, n_layers = 2, n_refiner_layers = 1, n_heads = dim // 64, n_kv_heads = dim // 64, cap_feat_dim = 16, axes_dims = [32, 16, 16], axes_lens = [1536, 512, 512])
    net.x_pad_token.data.fill_(1); net.cap_pad_token.data.fill_(1)
    vae = diffusers.AutoencoderKL(down_block_types = ["DownEncoderBlock2D"] * 4, up_block_types = ["UpDecoderBlock2D"] * 4, block_out_channels = [32] * 4, latent_channels = 16, shift_factor = 0.1159, scaling_factor = 0.3611)
    te = Qwen3Model(Qwen3Config(hidden_size = 16, intermediate_size = 16, num_hidden_layers = 2, num_attention_heads = 2, num_key_value_heads = 2, head_dim = 8, vocab_size = 4, max_position_embeddings = 2048))
    diffusers.ZImagePipeline(diffusers.FlowMatchEulerDiscreteScheduler(), vae, te, _tokenizer(), net).to(torch.bfloat16).save_pretrained(root)


def case(name, load_lora, **load):
    import numpy as np, torch
    from core.inference import diffusion as d, diffusion_lora as dl
    from safetensors.torch import save_file
    x = r["cases"][name] = {}; folder = tmp / name; folder.mkdir(); dl.loras_dir = lambda: folder; f = folder / "paper.safetensors"; clock = [1000]

    def publish(seed, rank = 8):
        g = torch.Generator().manual_seed(seed); w = {}
        for i in range(2):
            for q in "qkv":
                w[f"transformer.layers.{i}.attention.to_{q}.lora_A.weight"] = torch.randn(rank, 512, generator = g) * 0.12
                w[f"transformer.layers.{i}.attention.to_{q}.lora_B.weight"] = torch.randn(512, rank, generator = g) * 0.12
        save_file(w, str(f)); clock[0] += 1; os.utime(f, (clock[0], clock[0]))

    def start():
        b = d.DiffusionBackend(); b.load_pipeline(repo_id = str(tmp / "Z-Image-Turbo"), family_override = "z-image", local_files_only = True, **({"loras": [("paper", 1.0)]} if load_lora else {}), **load); return b

    def draw(b, on = True): return np.array(b.generate(prompt = "blue red", width = 512, height = 512, seed = 38, guidance = 0.0, steps = 4, loras = [("paper", 1.0)] if on else [])["images"][0].convert("RGB")).astype(int)
    diff = lambda p, q: [int((p != q).sum()), int(abs(p - q).max())]
    publish(1); b = start(); s = b._state
    x.update(quant = s.transformer_quant, device = str(s.device), speed = str(s.speed_optims)[:300], offload = s.offload_policy)
    one = [draw(b) for _ in range(3)]; x["old_repeats"] = [diff(one[1], one[2]), diff(one[0], one[2])]; x["fuse"] = d.lora_fuse_status(s.pipe); off = draw(b, False); draw(b); one = draw(b)
    publish(2); t = time.perf_counter()
    try: draw(b); x["first_s"] = round(time.perf_counter() - t, 2); new = draw(b)
    except Exception as e: x["refused"] = f"{type(e).__name__}: {e}"[:400]; new = None
    from core.inference import diffusion_lora_slot
    x["slots"] = diffusion_lora_slot.count(s.pipe); b.unload()
    b2 = start(); [draw(b2) for _ in range(2)]; fresh = draw(b2)
    if new is not None: x.update(new_vs_old = diff(new, one), new_vs_fresh_load = diff(new, fresh))
    x.update(fresh_vs_old = diff(fresh, one), old_vs_no_lora = diff(one, off), of = int(one.size))
    if load_lora:  # a file of a higher rank does not fit the loaded place
        publish(3, 16)
        try: draw(b2); x["higher_rank"] = "drawn"; x["higher_rank_vs_before"] = diff(draw(b2), fresh)
        except Exception as e: x["higher_rank"] = f"{type(e).__name__}: {e}"[:400]
    b2.unload()


try:
    import torch, unsloth, diffusers, peft
    r["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, peft = peft.__version__, cuda = torch.cuda.is_available(), card = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
except Exception: r["env_error"] = traceback.format_exc()[-1500:]
try:
    import core.inference.diffusion as dd; r["module"] = dd.__file__; model(tmp / "Z-Image-Turbo", 512)
    for n, l, k in (("int8", True, dict(transformer_quant = "int8")), ("bf16", False, dict(transformer_quant = "none")), ("default", True, {})):
        try: case(n, l, **k)
        except Exception: r["cases"].setdefault(n, {})["error"] = traceback.format_exc()[-1800:]
        print(n, json.dumps(r["cases"][n], default = str), flush = True); save()
except Exception: r["error"] = traceback.format_exc()[-2500:]
save(); print(json.dumps(r, default = str)[:6000], flush = True)
