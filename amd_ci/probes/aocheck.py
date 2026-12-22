"""On the card: Studio's RDNA int8 kernels with torchao's rounding against torchao's Int8Tensor (eager and compiled) and float64, on
real MiniMax-H3 video layers. usage: aocheck.py BACKEND OUT.json"""
import json, struct, sys, time, urllib.request
sys.path.insert(0, sys.argv[1])
import torch
import torch.nn.functional as F
from core.inference import diffusion_native_w8a8_rdna as rdna
from core.inference.diffusion_convrot import build_convrot_hadamard
from torchao.quantization import PerRow
from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor, QuantizeTensorToInt8Kwargs
U = "https://huggingface.co/unsloth/MiniMax-H3-FP8/resolve/main/MiniMax-H3-INT8-ConvRot.safetensors"
def get(a, b):
    for i in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(U, headers = {"Range": f"bytes={a}-{b}"}), timeout = 120).read()
        except Exception as e: err = e; time.sleep(3)
    raise err
n = struct.unpack("<Q", get(0, 7))[0]; H = json.loads(get(8, 7 + n)); DT = {"I8": torch.int8, "F32": torch.float32, "BF16": torch.bfloat16}
def T(k):
    h = H[k]; a, b = h["data_offsets"]; return torch.frombuffer(bytearray(get(8 + n + a, 7 + n + b)), dtype = DT[h["dtype"]]).view(h["shape"]).cuda()
assert rdna.prepare("cuda:0"), rdna.state()
G, res = 256, {"card": torch.cuda.get_device_name(0), "arch": rdna._card_arch(torch.device("cuda", 0)), "torch": torch.__version__, "layers": {}}
h = build_convrot_hadamard(G, device = "cuda", dtype = torch.bfloat16)
def stock(x, w): return F.linear((x.reshape(x.shape[0], -1, G) @ h).reshape(x.shape), w)
comp = torch.compile(stock, dynamic = True)
def ours(x, wq, ws, ao): q, s = rdna.rotq(x, G, ao); return rdna.w8a8_mm(q, s, wq, ws, None, x.dtype)
def variants(x, wq, ws):
    z = (x.reshape(x.shape[0], -1, G) @ h).reshape(x.shape); am = z.abs().amax(1, keepdim = True).float(); out = {}
    for n, sc in (("s32", am / 127.5), ("s16", (am / 127.5).bfloat16().float()), ("s32mul", am * (1.0 / 127.5))):
        for iv, inv in (("i64", (1.0 / sc.double()).float()), ("i32", 1.0 / sc)):
            q = (z * inv).round().clamp(-128, 127).to(torch.int8); acc = torch._int_mm(q, wq.t()).float() * sc
            out[f"{n}_{iv}"] = (acc * ws).bfloat16(); out[f"{n}_{iv}_mid16"] = (acc.bfloat16().float() * ws).bfloat16()
    return out
def ms(f, *a):
    for _ in range(3): f(*a)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(8): f(*a)
    torch.cuda.synchronize(); return round((time.perf_counter() - t) * 125, 2)
for fqn in ("transformer_blocks.25.attn.to_q", "transformer_blocks.25.attn.to_out.0", "transformer_blocks.25.ff.net.0.proj", "transformer_blocks.25.ff.net.2", "transformer_blocks.0.ff.net.2"):
    wq, ws = T(fqn + "._weight_qdata").contiguous(), T(fqn + "._weight_scale"); N, K = wq.shape
    w = Int8Tensor(wq, ws, [1, K], torch.bfloat16, zero_point = torch.zeros_like(ws, dtype = torch.int8), act_quant_kwargs = QuantizeTensorToInt8Kwargs(granularity = PerRow()))
    r = res["layers"][fqn] = {"K": K, "N": N}
    for M in (512, 15431):
        g = torch.Generator("cpu").manual_seed(M); c = torch.exp(torch.randn(K, generator = g) * .8); c[torch.randperm(K, generator = g)[:8]] *= 20
        x = torch.cat([(torch.randn(min(2048, M - i), K, generator = g) * c).bfloat16().cuda() for i in range(0, M, 2048)])
        e, cc, a, o = stock(x, w), comp(x, w), ours(x, wq, ws.view(-1).float(), True), ours(x, wq, ws.view(-1).float(), False)
        q1, s1 = rdna.rotq(x, G, True); q2, s2 = rdna.reference_rotq(x, G, True)
        d = {"eager==compiled": (e == cc).float().mean().item(), "ao==eager": (a == e).float().mean().item(), "ao==compiled": (a == cc).float().mean().item(), "today==eager": (o == e).float().mean().item(),
             "codes_diff_ao_vs_ref": (q1 != q2).float().mean().item(), "scales_equal": bool(torch.equal(s1, s2))}
        m = min(M, 1024); x64 = (x[:m].double().reshape(m, -1, G) @ h.float().double()).reshape(m, K); y = x64 @ (wq.double() * ws.double()).t()
        d["L2_to_float64"] = {k: round(((v[:m].double() - y).norm() / y.norm()).item(), 6) for k, v in dict(stock = e, compiled = cc, ao = a, today = o).items()}
        if M < 1000: d['variants eq compiled / eager'] = {k: (round((v == cc).float().mean().item(), 5), round((v == e).float().mean().item(), 5)) for k, v in variants(x, wq, ws.view(-1).float()).items()}
        if M > 1000: d["ms"] = dict(stock = ms(stock, x, w), compiled = ms(comp, x, w), ao = ms(lambda: ours(x, wq, ws.view(-1).float(), True)), today = ms(lambda: ours(x, wq, ws.view(-1).float(), False)))
        r[M] = d; print(fqn, M, json.dumps(d), flush = True)
        del x, e, cc, a, o, x64, y
res["broken"] = rdna._STATE.get("broken")
json.dump(res, open(sys.argv[2], "w"), indent = 1); print("DONE", res["broken"])
