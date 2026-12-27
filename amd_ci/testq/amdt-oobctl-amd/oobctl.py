"""Control: does a read past the end of a block fault at all here? A Triton kernel reads one value OFF bytes behind it."""
import sys, torch, triton, triton.language as tl
@triton.jit
def k(p, o, off): tl.store(o, tl.load(p + off))
off = int(sys.argv[1]); q = torch.zeros(20 << 20, dtype = torch.uint8, device = "cuda"); b = torch.empty(22 << 20, dtype = torch.uint8, device = "cuda"); o = torch.zeros(16, dtype = torch.uint8, device = "cuda")
del b; torch.cuda.empty_cache(); torch.cuda.synchronize(); k[(1,)](q, o, q.numel() + off); torch.cuda.synchronize(); print("CTL no fault", off, torch.__version__)
