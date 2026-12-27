"""Real gfx1151: does a small Wan GGUF take the INT8 multiply, and how far is it from fp32? Observes only."""
import argparse
import json
import os
import sys
import traceback
import types
from pathlib import Path


def observe():
    import torch
    obs = {"torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.is_available()}
    if not obs["gpu"]:
        return obs
    obs["arch"] = torch.cuda.get_device_properties(0).gcnArchName
    import gguf
    from diffusers import WanTransformer3DModel
    from diffusers.quantizers.gguf import utils as gu
    from core.inference import diffusion_gguf_compile as gc
    from core.inference import diffusion_gguf_exact as ex
    from core.inference import diffusion_gguf_w8a8 as w8

    obs["w8_file"] = w8.__file__
    ex.install_exact_dequant()
    obs["patched"] = gc.install_compiled_dequant()

    def wan():
        torch.manual_seed(0)
        return WanTransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=8, attention_head_dim=128, in_channels=16,
            out_channels=16, text_dim=256, freq_dim=256, ffn_dim=4096, num_layers=2,
            cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=64,
        ).eval()

    def pack(dit, kind):
        q = gguf.GGMLQuantizationType[kind]
        for name, lin in list(dit.blocks.named_modules()):
            if type(lin) is torch.nn.Linear:
                p = gu.GGUFLinear(lin.in_features, lin.out_features, bias=lin.bias is not None,
                                  compute_dtype=torch.bfloat16)
                raw = gguf.quants.quantize(lin.weight.detach().float().numpy(), q)
                p.weight = gu.GGUFParameter(torch.from_numpy(raw.copy()), requires_grad=False, quant_type=q)
                p.bias = lin.bias
                parent, _, leaf = name.rpartition(".")
                setattr(dit.blocks.get_submodule(parent), leaf, p)
        return dit

    def cast(dit, dtype):
        for p in dit.parameters():
            if not isinstance(p, gu.GGUFParameter):
                p.data = p.data.to(dtype)
        return dit.to("cuda:0")

    g = torch.Generator().manual_seed(1)
    x, txt = torch.randn(1, 16, 4, 32, 32, generator=g), torch.randn(1, 512, 256, generator=g)

    def run(dit, dtype):
        with torch.inference_mode():
            return dit(hidden_states=x.to("cuda", dtype), timestep=torch.tensor([500], device="cuda"),
                       encoder_hidden_states=txt.to("cuda", dtype), return_dict=False)[0].float().cpu()

    def rel(a, b):
        return float((a - b).norm() / b.norm())

    b16 = torch.bfloat16
    target = types.SimpleNamespace(device="cuda", backend="rocm", dtype=b16, torch_device="cuda:0")
    dense = run(cast(wan(), torch.float32), torch.float32)
    for name in ("wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.1-t2v-1.3b"):
        fam, o = types.SimpleNamespace(name=name), {}
        obs[name] = o
        dit = cast(pack(wan(), "Q4_0"), b16)
        plain = run(dit, b16)
        os.environ[w8.GGUF_W8A8_ENV] = "0"
        o["env_off_marked"] = w8.install(dit, fam, target)
        os.environ.pop(w8.GGUF_W8A8_ENV)
        o["precision_off_marked"] = w8.install(dit, fam, target, requested="none")
        o["off_bit_equal"] = bool(torch.equal(run(dit, b16), plain))
        o["marked"] = w8.install(dit, fam, target)
        calls = w8.call_count()
        got = run(dit, b16)
        o.update(calls=w8.call_count() - calls, finite=bool(got.isfinite().all()),
                 stored_vs_fp32=rel(plain, dense), now_vs_fp32=rel(got, dense), now_vs_stored=rel(got, plain))
        wide = cast(pack(wan(), "Q8_0"), b16)
        o["wide_marked"] = w8.install(wide, fam, target)
        if hasattr(w8, "install_all"):
            pair = [cast(pack(wan(), "Q4_0"), b16) for _ in range(2)]
            o["pair"] = w8.install_all(pair, fam, target)
            o["mixed_pair"] = w8.install_all([pair[0], wide], fam, target)
    obs["ltx_refusal"] = w8._refusal(types.SimpleNamespace(name="ltx-2.5"), target, None)
    return obs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state")
    ap.add_argument("--checkout")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    root = str(Path(a.checkout).resolve())
    sys.path[:0] = [root + "/studio/backend", root]
    try:
        obs = observe()
    except Exception:
        obs = {"error": traceback.format_exc()[-3000:]}
    obs["state"] = a.state
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
