"""gfx1151: real fla chunk_gated_delta_rule fwd + bwd; every listed kernel the launch autotunes is
narrowed to its one measured config (launch on the operand's device, which here is gfx115x)."""

import collections

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason = "needs ROCm"
)


def test_real_fla_launch_is_narrowed_on_gfx115x():
    import unsloth  # noqa: F401  (applies patch_fla_rocm_autotune)
    from unsloth.models import _utils as U

    arch = str(torch.cuda.get_device_properties(0).gcnArchName)
    if not arch.startswith("gfx115"):
        pytest.skip(arch)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.utils.cache import CachedAutotuner

    U.patch_fla_rocm_autotune()  # applied at model load in the product flow
    assert getattr(CachedAutotuner.prune_configs, "_unsloth_rocm_narrow", False)
    seen = collections.defaultdict(list)
    wrapped = CachedAutotuner.prune_configs

    def record(self, *args, **kwargs):
        out = wrapped(self, *args, **kwargs)
        seen[self.kernel_name].append((len(self.configs), len(out)))
        return out

    CachedAutotuner.prune_configs = record
    try:
        g = torch.Generator(device = "cuda").manual_seed(0)
        B, T, H, D = 1, 512, 4, 128
        r = lambda *s: torch.randn(*s, device = "cuda", dtype = torch.bfloat16, generator = g)
        q, k, v = (r(B, T, H, D).requires_grad_() for _ in range(3))
        gate = (-torch.rand(B, T, H, device = "cuda", generator = g) * 0.1).requires_grad_()
        beta = r(B, T, H).sigmoid().requires_grad_()
        o, _ = chunk_gated_delta_rule(q, k, v, gate, beta, use_qk_l2norm_in_kernel = True)
        o.float().sum().backward()
        torch.cuda.synchronize()
        assert torch.isfinite(o).all() and torch.isfinite(q.grad).all()
    finally:
        CachedAutotuner.prune_configs = wrapped
    listed = {name: calls for name, calls in seen.items() if name in U._FLA_ROCM_CONFIGS}
    print("pruned", dict(seen))
    assert listed, dict(seen)
    for name, calls in listed.items():
        assert all(after == 1 for _, after in calls), (name, calls)
