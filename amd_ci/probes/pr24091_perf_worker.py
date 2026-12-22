import os, json, time, statistics as st
import unsloth
from unsloth import FastLanguageModel
assert unsloth.__file__.startswith(os.environ["ARM_TREE"]), unsloth.__file__
import torch
import unsloth.models._decode_graphs as DG, unsloth.models.llama as L
from types import SimpleNamespace as NS
from transformers.modeling_outputs import BaseModelOutputWithPast
dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
R = {}
# CPU cost of the forward around a stub decoder, as generate calls it
h = torch.zeros(1, 1, 8)
fw = L.CausalLM_fast_forward(lambda self, i, p, **k: BaseModelOutputWithPast(last_hidden_state=h, past_key_values=p))
cfg = NS(output_attentions=False, output_hidden_states=False, model_type="llama", final_logit_softcapping=0, logit_scale=0, torch_dtype=torch.float32, dtype=torch.float32)
stub = NS(model=NS(), lm_head=torch.nn.Linear(8, 16, bias=False), training=False, config=cfg)
i = torch.zeros(1, 1, dtype=torch.long); c = ((torch.zeros(1,1,5,4),)*2,)*2; pos = torch.full((1,1), 5)
DG.ENABLED = False
with torch.no_grad():
    ts = []
    for _ in range(12):
        t = time.perf_counter()
        for _ in range(2000): fw(stub, input_ids=i, past_key_values=c, position_ids=pos, return_dict=True, use_cache=True)
        ts.append((time.perf_counter() - t) / 2000 * 1e6)
R["stub_us"] = min(ts)
model, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B", max_seq_length=1024, load_in_4bit=False, dtype=dt)
FastLanguageModel.for_inference(model)
N = 256
for mode, flag in (("eager", False), ("graph", True)):
    DG.ENABLED = flag
    for b in (1, 4):
        P = torch.randint(100, 5000, (b, 64), generator=torch.Generator().manual_seed(1)).cuda()
        def gen(n):
            torch.cuda.synchronize(); t = time.perf_counter()
            o = model.generate(input_ids=P, attention_mask=torch.ones_like(P), max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0)
            torch.cuda.synchronize(); return time.perf_counter() - t, o
        gen(N); gen(N)
        before = DG.stats(model) or {}
        torch.cuda.reset_peak_memory_stats()
        t1 = st.median(gen(1)[0] for _ in range(5))
        runs = [gen(N) for _ in range(4)]
        after = DG.stats(model) or {}
        R[f"{mode}_b{b}"] = {"ttft_ms": t1*1e3, "decode_tok_s": b*(N-1)/(st.median(r[0] for r in runs)-t1), "peak_mib": torch.cuda.max_memory_allocated()/2**20,
            "replays": after.get("replays", 0) - before.get("replays", 0), "tok": hash(tuple(runs[-1][1].flatten().tolist())), "free_mib": torch.cuda.mem_get_info()[0]/2**20}
R["gpu"] = torch.cuda.get_device_name(0)
print("RESULT " + json.dumps(R))
