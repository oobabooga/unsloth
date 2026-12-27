"""FastLanguageModel, GGUF, for_inference: LoRA after / inside. Share of a 0.02% LoRA per layer through matmul_lora, and whole prompts in turns"""
import os, statistics as st, time, torch, unsloth, json
from unsloth import FastLanguageModel as FM
from unsloth.models import gguf_packed as gp
from unsloth.kernels import utils as U
C = torch.cuda; m, tok = FM.from_pretrained("unsloth/Qwen3-4B-GGUF", gguf_file = os.environ.get("GF", "Qwen3-4B-Q4_K_M.gguf"), gguf_packed = True, max_seq_length = 2304, dtype = None, load_in_4bit = False)
m = FM.get_peft_model(m, r = 16, lora_alpha = 16, random_state = 3407, use_gradient_checkpointing = "unsloth", target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
FM.for_inference(m); ON = [True]; real = gp._eval_joins_lora; gp._eval_joins_lora = lambda d: ON[0]; print("EF", C.get_device_name(), torch.__version__, flush = True)
lay = m.base_model.model.model.layers[3]; L = {"q": lay.self_attn.q_proj, "gate": lay.mlp.gate_proj, "down": lay.mlp.down_proj}
with torch.inference_mode():
    for n, l in L.items():
        b = l.base_layer; A, B = l.lora_A["default"].weight.data.to(torch.bfloat16), torch.randn_like(l.lora_B["default"].weight.data.to(torch.bfloat16)); s0 = b.mxfp4_quant_state(); W = b.weight_packed
        for rows in (2, 16, 128, 256, 1024, 2047):
            x = torch.randn(1, rows, b.in_features, device = "cuda", dtype = torch.bfloat16); base = U.matmul_lora(x, W, s0, None, None, None).float(); sg = (x.float() @ A.float().t()) @ B.float().t(); k = float(2e-4 * base.norm() / sg.norm()); sg *= k; out = []
            for a in (0, 1): ON[0] = bool(a); y = U.matmul_lora(x, W, s0, A, B, k).float(); out.append(round(float(((y - base) * sg).double().sum() / sg.double().square().sum()), 3))
            print("EF share", n, b.ggml_type_name, rows, "after", out[0], "inside", out[1], flush = True)
    ids = torch.randint(1000, 90000, (1, 2047), device = "cuda")
    for T in (128, 160, 200, 256, 512, 1024, 2047):
        x = ids[:, :T]; mask = torch.ones_like(x); R = {0: [], 1: []}
        for r in range(8):
            for a in ((0, 1, 1, 0) if r % 2 else (1, 0, 0, 1)):
                ON[0] = bool(a); m(input_ids = x, attention_mask = mask, use_cache = False); C.synchronize(); s = time.perf_counter()
                for _ in range(3): m(input_ids = x, attention_mask = mask, use_cache = False)
                C.synchronize(); R[a].append((time.perf_counter() - s) / 3 * 1e3)
        v = [st.median(R[a]) for a in (0, 1)]; print("EF prompt", T, "ms after", round(v[0], 2), "inside", round(v[1], 2), "ratio", round(v[1] / v[0], 4), "spread", [round(max(R[a]) - min(R[a]), 2) for a in (0, 1)], flush = True)
print("EFDONE")
