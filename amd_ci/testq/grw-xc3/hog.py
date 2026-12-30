# a second program on the same GPU
import torch, time
x = torch.randn(3000, 3000, device = "cuda"); t = time.time()
while time.time() - t < 900: y = x @ x; torch.cuda.synchronize()
