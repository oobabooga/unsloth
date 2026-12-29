"""On a ROCm card no eager FP8 row layer may take the two launches, whatever number the card reports."""
import torch, unsloth
from torchao.quantization import quantize_
import torchao.float8.inference as hw
from unsloth.kernels import fp8 as F8, utils as U
from unsloth.models import loader_utils as L

assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"
print("tree", unsloth.__file__, torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
import torchao.quantization.quant_api as qa
import torchao.utils as tu
print("torchao accepts this card for FP8 rows:", tu.is_sm_at_least_89() or tu.is_MI300())
for m in (hw, qa):
    m.is_sm_at_least_89 = m.is_MI300 = lambda: True
layer = torch.nn.Linear(512, 256, bias = False, dtype = torch.bfloat16)
quantize_(layer, L._get_torchao_fp8_config("row"))
layer = layer.cuda()
X = torch.randn(1, 5, 512, dtype = torch.bfloat16, device = "cuda")
launched, probed = [], []
F8._fp8_rowwise_direct = lambda *a, **k: launched.append(1)
F8._fp8_rowwise_backend = lambda d: probed.append(1) or "scaled_mm"
real = torch.cuda.get_device_capability
for cap in (real(0), (8, 9), (12, 0)):
    F8._fp8_eager_rows_timed.cache_clear()
    torch.cuda.get_device_capability = lambda *a, cap = cap, **k: cap
    with torch.no_grad():
        out = U.float8_row_linear(X, layer.weight)
    assert out is None and not launched and not probed, cap
    print("capability", cap, "-> torchao keeps the layer")
torch.cuda.get_device_capability = real
L._enable_float8_tensor_backward(torch.nn.Sequential(layer))
print("ROCM_ROWS_OK")
