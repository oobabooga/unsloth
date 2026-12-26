# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import json
from pathlib import Path

def exercise(args):
    import unsloth
    import torch
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer
    from peft import LoraConfig, get_peft_model
    from unsloth.models.llama import FastLlamaModel
    from unsloth.kernels import fast_lora
    assert Path(unsloth.__file__).resolve().parent == Path(args.checkout).resolve() / "unsloth"
    assert torch.cuda.is_available()
    print("ARM", args.state, unsloth.__file__, torch.cuda.get_device_name(), torch.__version__, transformers.__version__)
    def _fast_inner_training_loop(*args, **kwargs):
        raise AssertionError
    Trainer._inner_training_loop = _fast_inner_training_loop
    dtype = torch.bfloat16
    rows = {}
    for act in ["relu", "gelu", "silu"]:
        torch.manual_seed(3407)
        config = LlamaConfig(hidden_act=act, vocab_size=64, hidden_size=128, intermediate_size=256,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, use_cache=False)
        net = LlamaForCausalLM(config).to(device="cuda", dtype=dtype)
        net.max_seq_length = 64
        model = get_peft_model(net, LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM",
            target_modules=["gate_proj","up_proj","down_proj","q_proj","k_proj","v_proj","o_proj"]))
        layer = net.model.layers[0]
        mlp = layer.mlp
        ref = mlp.forward
        model = FastLlamaModel.patch_peft_model(model, use_gradient_checkpointing=False)
        attention = layer.self_attn.apply_qkv is fast_lora.apply_lora_qkv and layer.self_attn.apply_o is fast_lora.apply_lora_o
        fused = mlp.forward.__func__ is fast_lora.apply_lora_mlp_swiglu
        x = torch.randn(2, 24, 128, device="cuda", dtype=dtype)
        dy = torch.randn_like(x)
        def step(fn):
            model.zero_grad(set_to_none=True)
            z = x.clone().requires_grad_()
            y = fn(z * 1)
            (y.float() * dy).sum().backward()
            g = torch.cat([p.grad.flatten().float() for n,p in mlp.named_parameters() if "lora_B" in n])
            return y.detach().float(), g
        y0, g0 = step(ref)
        for mode, fn in [("eager", mlp), ("compiled", torch.compile(mlp, backend="aot_eager", fullgraph=True))]:
            y,g = step(fn)
            key = act + "/" + mode
            row = dict(attention=attention, fused=fused, output_error=(y-y0).abs().max().item(), grad_error=((g-g0).norm()/g0.norm()).item(), grad=g.norm().item())
            print("ACTIVATION", args.state, key, row)
            rows[key] = row
    args.out.write_text(json.dumps(dict(rows=rows, hip=torch.version.hip, device=str(x.device))), encoding="utf-8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--out", required=True, type=Path)
    exercise(parser.parse_args())
