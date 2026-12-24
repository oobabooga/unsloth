"""Share of a 0.02% LoRA left when the layer runs inside torch.compile (Inductor), as the decoder blocks of FastModel do. off = UNSLOTH_LORA_FIRST_PEFT=0."""
import json, os, torch, peft, bitsandbytes as bnb
import unsloth
from unsloth.kernels import fast_lora as FL
from unsloth_zoo import compiler
compiler.patch_lora_forwards({}); dev, dt = "cuda", torch.bfloat16
share = lambda c, e: round(((c.double() * e.double()).sum() / e.double().square().sum()).item(), 4)
def model(bits, drop):
    torch.manual_seed(0); lin = torch.nn.Linear(1024, 768, bias=True); W = lin.weight.data.normal_(0, 0.03).to(dt)
    if bits == "4bit":
        q = bnb.nn.Linear4bit(1024, 768, bias=True, compute_dtype=dt, quant_type="nf4"); q.weight = bnb.nn.Params4bit(W, requires_grad=False, quant_type="nf4"); q.bias = torch.nn.Parameter(lin.bias.data.to(dt)); lin = q
    net = torch.nn.Sequential(lin.to(dev) if bits == "4bit" else lin.to(dev, dt)).requires_grad_(False); net.is_loaded_in_4bit = bits == "4bit"
    m = peft.get_peft_model(net, peft.LoraConfig(r=16, lora_alpha=16, lora_dropout=drop, target_modules=["0"])); l = m.base_model.model[0]
    a, b = l.lora_A["default"].weight, l.lora_B["default"].weight
    with torch.no_grad(): b.normal_(); b.mul_(2e-4 * W.float().norm().to(dev) / (b @ a).norm())
    return m, l, a, b
x0 = torch.randn(4, 1024, 1024, device=dev).to(dt); dy = torch.randn(4, 1024, 768, device=dev).to(dt); bad = 0
for bits in ("bf16", "4bit"):
    for drop in (0.0, 0.05):
        for on in (0, 1):
            m, l, a, b = model(bits, drop); os.environ["UNSLOTH_LORA_FIRST_PEFT"] = str(on); marked = FL.enable_lora_first_peft_forward(m); (l.train if drop else l.eval)()
            for mode in ("eager", "compiled"):
                torch._dynamo.reset(); FL.LORA_FIRST_PEFT_STATS.clear(); f = torch.compile(l) if mode == "compiled" else l
                def run():
                    x = x0.clone().requires_grad_(True); torch.manual_seed(1); torch.cuda.manual_seed_all(1)
                    with torch.autocast(dev, dt): y = f(x)
                    y.backward(dy); return y.detach(), x.grad
                y1, g1 = run(); keep = b.detach().clone(); b.data.zero_(); y0, g0 = run(); b.data.copy_(keep)
                A, B = a.double(), keep.double(); out = share(y1.double() - y0.double(), (x0.double() @ A.T) @ B.T); dx = share(g1.double() - g0.double(), (dy.double() @ B) @ A)
                bad += bool(on and (abs(out - 1) > 0.05 or abs(dx - 1) > 0.05)); print("CSHARE", json.dumps(dict(bits=bits, dropout=drop, arm="new" if on else "off", mode=mode, marked=marked, out=out, dx=dx, fused=FL.LORA_FIRST_PEFT_STATS["fused"], graphs=torch._dynamo.utils.counters["stats"].get("unique_graphs", 0), breaks=dict(torch._dynamo.utils.counters["graph_break"]))), flush=True)
print("CSHARE_DONE bad", bad, torch.__version__, torch.cuda.get_device_name(0)); raise SystemExit(bad)
