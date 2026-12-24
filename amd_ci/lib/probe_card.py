"""Before any download: the probe runs on a small stand-in model with the real kernels, compiles once per block kind, and its result file is complete. probe_card.py HEAD_TREE"""
import json, os, sys, tempfile, torch
from safetensors.torch import save_file
d = tempfile.mkdtemp(dir=os.environ["AMD_CI_WORK"]); g = torch.Generator().manual_seed(0); K = 1024; N = 80
names = [f"transformer_blocks.{b}.{k}" for b in range(N) for k in ("attn.to_q", "ff.net.2")]
w = {n + ".weight": (torch.randn(K, K, generator=g) * 0.02).bfloat16() for n in names}
save_file(w, d + "/a.safetensors"); json.dump({"weight_map": {k: "a.safetensors" for k in w}}, open(d + "/diffusion_pytorch_model.safetensors.index.json", "w"))
os.environ.update(H3_REF16_DIR=d, H3_PROBE_OUT=d + "/out.jsonl", H3_PROBE_TEST="1"); sys.path.insert(0, sys.argv[1] + "/studio/backend")
from core.inference import diffusion_native_w8a8_rdna as R, h3_probe as P
from core.inference.diffusion_convrot import build_convrot_hadamard, quantize_convrot_int8_weight
CARD = torch.cuda.is_available(); dev = torch.device("cuda:0" if CARD else "cpu")
if CARD: assert R.prepare(dev), R.state()
else: R.rotq, R.w8a8_mm = R.reference_rotq, lambda q, s, w, ws, b, t: R.reference_mm(q, s, w, ws, b, t)
class L(torch.nn.Module):
    act_int8 = True; rot_group = 256; out_features = K
    def __init__(s, n):
        super().__init__(); c, z = quantize_convrot_int8_weight(w[n + ".weight"], 256); s.weight_q = c.to(dev); s.weight_scale = z.float().reshape(-1).view(torch.int32).to(dev); s.bias = None
    def forward(s, x): return torch.ops.h3probe.mul(x, s._probe, K)
class Blk(torch.nn.Module):
    def __init__(s, b): super().__init__(); s.attn = torch.nn.Module(); s.attn.to_q = L(f"transformer_blocks.{b}.attn.to_q"); s.ff = torch.nn.Module(); s.ff.net = torch.nn.ModuleDict({"2": L(f"transformer_blocks.{b}.ff.net.2")})
    def forward(s, x): return x + s.ff.net["2"](torch.nn.functional.silu(s.attn.to_q(x)))
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.transformer_blocks = torch.nn.ModuleList(Blk(b) for b in range(N))
    def forward(s, hidden_states, video_indices, audio_indices, text_indices, timestep, return_dict=False):
        x = hidden_states
        for b in s.transformer_blocks: x = b(x)
        return x[:, video_indices], x[:, audio_indices]
m = M(); P.attach(m)
for b in m.transformer_blocks: b.compile(fullgraph=True)
S = 4000 if CARD else 400; i = torch.arange(S, device=dev); kw = dict(text_indices=i[:50], audio_indices=i[50:150], video_indices=i[150:], timestep=torch.tensor([0.5], device=dev))
with torch.no_grad():
    for c in range(P.WARM + 2 * P.STEPS): m(hidden_states=torch.randn(1, S, K, device=dev, generator=torch.Generator(device=dev).manual_seed(c)).bfloat16(), **kw)
rows = [json.loads(x) for x in open(d + "/out.jsonl")]; lay, pas = [r for r in rows if r["what"] == "layer"], [r for r in rows if r["what"] == "pass"]
from torch._dynamo.utils import counters
print(json.dumps(lay[0], indent=0)); print(json.dumps(pas[1])); n = counters["stats"]["unique_graphs"]; print("PROBE_CARD", dev, "graphs", n, "layer rows", len(lay), "passes", len(pas), "ours = plain, least", min(r["ours_is_plain"] for r in lay))
sys.exit(0 if n <= 3 and len(lay) == 6 * 4 * 2 * 3 and len(pas) == 6 else 4)
