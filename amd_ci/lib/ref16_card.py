"""Before any download: 100 blocks with the 16-bit reference op compile once on the card, in 16 bits, and give the 16-bit product."""
import json, os, sys, tempfile, torch
from safetensors.torch import save_file
d = tempfile.mkdtemp(dir=os.environ["AMD_CI_WORK"]); g = torch.Generator().manual_seed(0)
w = {f"b.{i}.weight": (torch.randn(512, 512, generator=g) * 0.02).bfloat16() for i in range(301)}
save_file(w, d + "/a.safetensors"); json.dump({"weight_map": {k: "a.safetensors" for k in w}}, open(d + "/diffusion_pytorch_model.safetensors.index.json", "w"))
os.environ["H3_REF16_DIR"] = d; sys.path.insert(0, sys.argv[1] + "/studio/backend")
from core.inference import h3_ref16 as R
from core.inference.diffusion_convrot import build_convrot_hadamard
H = build_convrot_hadamard(256, device=torch.device("cpu"), dtype=torch.float64); dev = "cuda" if torch.cuda.is_available() else "cpu"
class L(torch.nn.Module):
    act_int8 = True
    def __init__(s, x):
        super().__init__(); r = (x.double().view(512, -1, 256) @ H).view(512, -1); c = r.abs().amax(1, keepdim=True) / 127; s.weight_q = (r / c).round().to(torch.int8); s.weight_scale = c.float()
    def forward(s, x): return torch.ops.h3ref16.mul(x, s._ref16, 512)
class B(torch.nn.Module):
    def __init__(s, l): super().__init__(); s.l = l
    def forward(s, x): return s.l(x) * 2
m = torch.nn.Module(); m.b = torch.nn.ModuleList(L(x) for x in w.values()); R.attach(m); x = torch.randn(1, 20, 512, device=dev).bfloat16()
if len(sys.argv) > 2:  # self-test of the guard: a number per block, as in the failed trial
    for l in m.b: l._ref16 = int(l._ref16)
    L.forward = lambda s, x: torch.ops.h3ref16.mul(x, torch.full((), s._ref16), 512)
for k in range(100):
    b = B(m.b[k]); b.compile(fullgraph=True); o = b(x); want = torch.nn.functional.linear(x, w[f"b.{k}.weight"].to(dev)) * 2
    assert o.dtype == torch.bfloat16 and torch.equal(o, want), (k, o.dtype)
n = R.graphs(); print("REF16_CARD", dev, "100 blocks,", n, "compiles"); sys.exit(0 if n <= 2 else 4)
