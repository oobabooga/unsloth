"""torch.compile after the guard: does the code its workers make still hold unsafe pairs?"""
import studioplug, torch
def f(x, w): return (torch.nn.functional.silu(x @ w) * x.sum(-1, keepdim = True)).softmax(-1) + x.exp().tanh()
x, w = torch.randn(64, 256, device = "cuda"), torch.randn(256, 256, device = "cuda")
a, b = f(x, w), torch.compile(f)(x, w); print("COMPILED error", float((a - b).abs().max()), flush = True)
