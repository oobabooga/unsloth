# one bf16 product on the card against float32 rounded to nearest and cut off
import torch, unsloth, triton, triton.language as tl
@triton.jit
def mul(X, Y, OUT, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < N; tl.store(OUT + i, tl.load(X + i, mask = m) * tl.load(Y + i, mask = m), mask = m)
torch.manual_seed(0); n = 1 << 20; bf = torch.bfloat16; x, y = (torch.randn(n, device = "cuda", dtype = bf) for _ in "ab"); o = torch.empty_like(x)
mul[((n + 1023) // 1024,)](x, y, o, n, B = 1024, num_warps = 4); torch.cuda.synchronize(); e = x.float() * y.float(); near = e.to(bf); cut = (e.view(torch.int32) & -65536).view(torch.float32).to(bf)
print("MUL", triton.__version__, "equal to nearest", f"{float((o == near).float().mean()):.4f}", "equal to cut off", f"{float((o == cut).float().mean()):.4f}", "mean relative error", f"{float((o.double() / e.double() - 1).mean()):.6f}", "nearest", f"{float((near.double() / e.double() - 1).mean()):.6f}", flush = True)
