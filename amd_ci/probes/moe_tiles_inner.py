"""Runs inside a torch venv: pretuned forward tiles + shortlist dX / dW autotune on this GPU."""
import json, os, sys, time, traceback, types

checkout, out_path = sys.argv[1], sys.argv[2]
sys.path.insert(0, checkout)
import importlib.machinery as im
for name in ("unsloth", "unsloth.kernels", "unsloth.kernels.moe"):
    m = types.ModuleType(name)
    m.__path__ = [os.path.join(checkout, *name.split("."))]
    m.__spec__ = im.ModuleSpec(name, None, is_package=True)
    m.__spec__.submodule_search_locations = m.__path__
    sys.modules[name] = m
import torch, triton
# interface.py reads these from the unsloth package; the stubs avoid importing its full __init__.
sys.modules["unsloth"].DEVICE_TYPE = "hip" if torch.version.hip else "cuda"
_dt = types.ModuleType("unsloth.device_type")
_dt.cuda_visible_capabilities = lambda: [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
sys.modules["unsloth.device_type"] = _dt
_ku = types.ModuleType("unsloth.kernels.utils")
_ku.torch_gpu_device = torch.cuda.device
sys.modules["unsloth.kernels.utils"] = _ku

obs = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
       "gpu_available": torch.cuda.is_available(), "python": sys.executable}
try:
    obs["arch"] = torch.cuda.get_device_properties(0).gcnArchName
except Exception as e:
    obs["arch"] = f"ERR {e}"

from unsloth.kernels.moe import autotune_cache as ac
from unsloth.kernels.moe.grouped_gemm.kernels import autotuning as at
from unsloth.kernels.moe.grouped_gemm.kernels.forward import _grouped_gemm_forward_kernel
from unsloth.kernels.moe.grouped_gemm.kernels.backward import (
    _autotuned_grouped_gemm_dX_kernel, _autotuned_grouped_gemm_dW_kernel)
obs["unsloth_file"] = ac.__file__
dev = "cuda"
NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count


def err(e):
    return f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300] if str(e).strip() else ''}"


def routing(E, T, seed):
    g = torch.Generator().manual_seed(seed)
    sizes = torch.full((E,), T // E, dtype=torch.int32)
    sizes[: T - int(sizes.sum())] += 1
    perm = torch.randperm(T, generator=g).to(torch.int32)
    return sizes.to(dev), perm.to(dev)


def ref_fwd(X, W, sizes, perm):
    Xp = X[perm.long()]
    out, s = [], 0
    for e, n in enumerate(sizes.tolist()):
        out.append(Xp[s:s + n].float() @ W[e].float().T); s += n
    return torch.cat(out)


fwd = {}
for (E, H, I), _ in sorted(at._ROCM_PRETUNED_CONFIGS["gfx1151"].items()):
    key = f"{E}x{H}x{I}"
    r = {}
    try:
        cfg = ac._pretuned_moe_configs(E, H, I, torch.bfloat16, torch.bfloat16, device=0)
        if cfg is None:
            r["error"] = "no pretuned configs returned"; fwd[key] = r; continue
        c = cfg[0]
        r["tile"] = [c.BLOCK_SIZE_M, c.BLOCK_SIZE_N, c.BLOCK_SIZE_K, c.num_warps, c.num_stages]
        N, K, T = 2 * I, H, 8 * E
        g = torch.Generator().manual_seed(0)
        X = (torch.randn(T, K, generator=g) / K ** 0.5).to(dev, torch.bfloat16)
        W = torch.randn(E, N, K, generator=g).to(dev, torch.bfloat16)
        sizes, perm = routing(E, T, 1)
        y = torch.empty(T, N, device=dev, dtype=torch.bfloat16)
        ck = _grouped_gemm_forward_kernel[(NUM_SMS,)](
            x_ptr=X, w_ptr=W.view(-1, K), y_ptr=y, m_sizes_ptr=sizes, gather_indices_ptr=perm,
            topk_weights_ptr=None, NUM_EXPERTS=E, NUM_TOKENS=T, TOPK=1, N=N, K=K, NUM_SMS=NUM_SMS,
            BLOCK_SIZE_M=c.BLOCK_SIZE_M, BLOCK_SIZE_N=c.BLOCK_SIZE_N, BLOCK_SIZE_K=c.BLOCK_SIZE_K,
            PERMUTE_X=True, PERMUTE_Y=False, FLATTEN=True, USE_TMA_LOAD_W=False, USE_TMA_LOAD_X=False,
            USE_TMA_STORE=False, num_warps=c.num_warps, num_stages=c.num_stages)
        torch.cuda.synchronize()
        r["lds"] = int(getattr(ck.metadata, "shared", -1))
        ref = ref_fwd(X, W, sizes, perm)
        r["rel_err"] = float((y.float() - ref).norm() / ref.norm())
        r["ok"] = bool(torch.isfinite(y).all()) and r["rel_err"] < 2e-2
    except Exception as e:
        r["error"] = err(e)
    fwd[key] = r
obs["fwd"] = fwd

# Shortlist: N = K = 2880 (128 divides neither), 32 experts, 32 rows each (drops the 128-row tile).
E, N, K, T = 32, 2880, 2880, 1024
obs["shortlist"] = {"dX": at.autotune_shortlist("dX"), "dW": at.autotune_shortlist("dW")}
g = torch.Generator().manual_seed(2)
sizes, perm = routing(E, T, 3)
dY = (torch.randn(T, N, generator=g) / N ** 0.5).to(dev, torch.bfloat16)
W = (torch.randn(E, N, K, generator=g)).to(dev, torch.bfloat16)
X = torch.randn(T, K, generator=g).to(dev, torch.bfloat16)
bw = {}
r = {}
try:
    dX = torch.zeros(T, K, device=dev, dtype=torch.bfloat16)
    t0 = time.time()
    _autotuned_grouped_gemm_dX_kernel[(NUM_SMS,)](
        dY_ptr=dY, w_ptr=W.view(-1, K), gather_indices_ptr=perm, m_sizes_ptr=sizes, dX_ptr=dX,
        NUM_EXPERTS=E, NUM_TOKENS=T, TOPK=1, N=N, K=K, NUM_SMS=NUM_SMS, PERMUTE_X=True, PERMUTE_Y=False,
        FLATTEN=True)
    torch.cuda.synchronize()
    r["tune_s"] = time.time() - t0
    best = _autotuned_grouped_gemm_dX_kernel.best_config
    r["best"] = [best.kwargs.get("BLOCK_SIZE_M"), best.kwargs.get("BLOCK_SIZE_N"), best.kwargs.get("BLOCK_SIZE_K"), best.num_warps, best.num_stages]
    ref, s = torch.zeros(T, K, device=dev), 0
    for e, n in enumerate(sizes.tolist()):
        ref[perm[s:s + n].long()] = dY[s:s + n].float() @ W[e].float(); s += n
    r["rel_err"] = float((dX.float() - ref).norm() / ref.norm())
    r["ok"] = r["rel_err"] < 2e-2
except Exception as e:
    r["error"] = err(e)
bw["dX"] = r
r = {}
try:
    dW = torch.zeros(E, N, K, device=dev, dtype=torch.bfloat16)
    t0 = time.time()
    _autotuned_grouped_gemm_dW_kernel[(NUM_SMS,)](
        x_ptr=X, dY_ptr=dY, m_sizes_ptr=sizes, gather_indices_ptr=perm, dW_ptr=dW.view(-1, K),
        NUM_TOKENS=T, TOPK=1, NUM_EXPERTS=E, N=N, K=K, NUM_SMS=NUM_SMS, PERMUTE_X=True, PERMUTE_Y=False)
    torch.cuda.synchronize()
    r["tune_s"] = time.time() - t0
    best = _autotuned_grouped_gemm_dW_kernel.best_config
    r["best"] = [best.kwargs.get("BLOCK_SIZE_M"), best.kwargs.get("BLOCK_SIZE_N"), best.kwargs.get("BLOCK_SIZE_K"), best.num_warps, best.num_stages]
    Xp = X[perm.long()].float()
    ref, s = torch.empty(E, N, K, device=dev), 0
    for e, n in enumerate(sizes.tolist()):
        ref[e] = dY[s:s + n].float().T @ Xp[s:s + n]; s += n
    r["rel_err"] = float((dW.float() - ref).norm() / ref.norm())
    r["ok"] = r["rel_err"] < 2e-2
except Exception as e:
    r["error"] = err(e)
bw["dW"] = r
obs["backward_2880"] = bw
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(obs, f, indent=1)
