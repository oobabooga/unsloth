"""two.py ARM(main|fix|eager|stock): what does engine 1 answer after engine 2 was loaded in the same process?"""
import os, sys
arm = sys.argv[1]
stock = arm.startswith("stock")
if arm == "noestimate": os.environ["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
if arm == "triton": os.environ["UNSLOTH_VLLM_DENSE_LORA"] = "0"
name = "unsloth/Qwen3-0.6B-bnb-4bit"
import vllm
from vllm import SamplingParams
old = vllm.LLM.__init__
def init(self, *a, **k):
    if "eager" in arm: k["enforce_eager"] = True
    c = k.get("compilation_config")
    if arm == "owncompile": k.pop("compilation_config", None)
    if arm == "noinductorflags": c.inductor_compile_config = {}
    if arm == "nowarmup": c.cudagraph_num_of_warmups = 0
    if arm == "fulldecode":
        from vllm.config import CUDAGraphMode
        c.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    if arm == "piecewise":
        from vllm.config import CUDAGraphMode
        c.cudagraph_mode = CUDAGraphMode.PIECEWISE
    if arm == "nohead": k.pop("hf_overrides", None)
    print("RESULT args", str(k.get("compilation_config"))[-900:], flush = True)
    return old(self, *a, **k)
vllm.LLM.__init__ = init
sp = SamplingParams(temperature = 0.0, max_tokens = 12, logprobs = 0)
def show(what, o):
    o = o[0].outputs[0]
    t = list(o.token_ids); p = [round(next(iter(d.values())).logprob, 4) for d in o.logprobs]
    print("RESULT two", arm, what, t[:6], p[:4], flush = True)
    return t, p
if stock:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-0.6B")
    kw = dict(model = name if "bnb" in arm else "unsloth/Qwen3-0.6B", dtype = "half", enable_lora = "lora" in arm, max_num_batched_tokens = 2048, gpu_memory_utilization = 0.3, max_model_len = 512, enable_prefix_caching = True)
    e1 = vllm.LLM(**kw)
    kw["gpu_memory_utilization"] = 0.55
    load2 = lambda: vllm.LLM(**kw)
    gen = lambda text, r = None: e1.generate([text], sp)
    lora = lambda: None
else:
    import torch
    from unsloth import FastLanguageModel
    import contextlib, unsloth_zoo.vllm_utils as vu
    nothing = lambda *a, **k: None
    if arm == "nohold": vu._vllm_cublas_workspace_held = lambda *a, **k: contextlib.nullcontext(False)
    if arm == "nocapture": vu.patch_vllm_graph_capture = nothing
    if arm == "nodense": vu.patch_vllm_dense_single_lora = nothing
    if arm == "noadd": vu.vllm_lora_add.install = nothing
    if arm == "nologp": vu.patch_vllm_processed_logprobs_fast_path = nothing
    if arm == "noinductor": vu.patch_vllm_set_inductor_config = nothing
    load = dict(model_name = "unsloth/Qwen3-0.6B" if "16" in arm else name, load_in_4bit = "16" not in arm, fast_inference = True, max_seq_length = 512, max_lora_rank = 16, gpu_memory_utilization = 0.3)
    model, tok = FastLanguageModel.from_pretrained(**load)
    model = FastLanguageModel.get_peft_model(model, r = 16, lora_alpha = 16, target_modules = ["q_proj", "v_proj", "o_proj"])
    def fill(seed, scale):
        torch.manual_seed(seed)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n: p.copy_(torch.randn(p.shape).to(p) * scale)
    load2 = lambda: FastLanguageModel.from_pretrained(**load)
    gen = lambda text, r = None: model.fast_generate([text], sampling_params = sp, lora_request = r)
    lora = lambda: model.load_lora("step", load_tensors = True)
text = tok.apply_chat_template([{"role": "user", "content": "Name three colors of the rainbow."}], tokenize = False, add_generation_prompt = True)
other = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France? Answer in one word."}], tokenize = False, add_generation_prompt = True)
base = show("before, no adapter", gen(text)); base2 = show("before, other prompt", gen(other))
def graphs():
    from vllm.compilation.cuda_graph import CUDAGraphWrapper as W
    return sorted(sum(e.cudagraph is not None for e in w.concrete_cudagraph_entries.values()) for w in W._all_instances)
print("RESULT graphs held", arm, "one engine", graphs()[-40:], flush = True)
second = load2()
print("RESULT graphs held", arm, "two engines", graphs()[-80:], flush = True)
import vllm.envs as ve; print("RESULT estimate flag", arm, ve.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS)
print("SECOND LOADED", flush = True)
n1 = show("after, other prompt, 1st request", gen(other)); n2 = show("after, other prompt, 2nd request", gen(other)); n3 = show("after, first prompt", gen(text))
if stock: n4 = second.generate([other], sp)
else: n4 = second[0].fast_generate([other], sampling_params = sp)
n4 = show("second engine, other prompt", n4)
print("RESULT same as before", arm, "1st", n1 == base2, "2nd", n2 == base2, "first prompt", n3 == base, "second engine", n4 == base2)
