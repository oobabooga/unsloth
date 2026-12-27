"""Smallest case: x.T @ g in bfloat16 reads past the end of x on RDNA4 (hipBLASLt of ROCm 7.2 and 7.14, not of 10.2).
x ends exactly where its memory block ends and nothing is mapped behind it, so the read is a page fault.
python oobmin.py [tokens] [width of x] [width of g] [bytes left free behind x]"""
import sys
import torch

tokens, small, wide, free = [int(v) for v in sys.argv[1:]] + [377, 12, 5760, 0][len(sys.argv) - 1:]
print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).gcnArchName)
block = torch.empty(20 << 20, dtype = torch.uint8, device = "cuda")
behind = torch.empty(22 << 20, dtype = torch.uint8, device = "cuda")
size = tokens * small * 2
x = block[block.numel() - size - free : block.numel() - free].view(torch.bfloat16).view(tokens, small).fill_(0.01)
g = torch.full((tokens, wide), 0.01, dtype = torch.bfloat16, device = "cuda")
out = torch.empty((small, wide), dtype = torch.bfloat16, device = "cuda")
del behind
torch.cuda.empty_cache()
torch.cuda.synchronize()
torch.matmul(x.t(), g, out = out)
torch.cuda.synchronize()
print("no fault, first value", out[0, 0].item(), "expected about", tokens * 1e-4)
