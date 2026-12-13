"""One cell: a small bf16 weight steps first, then a weight whose moment / weight / grad storage is over 2 GiB, on the
same 8-bit / 32-bit AdamW per-weight route. Uniform gradient, so every element must take the same update."""
import json, os, sys, time
out_path, cell = sys.argv[1], sys.argv[2]
r = {"cell": cell}
def save():
    open(out_path, "w").write(json.dumps(r, default=str))
try:
    import unsloth  # noqa: F401
    import torch
    r["torch"] = torch.__version__; r["hip"] = torch.version.hip
    r["arch"] = torch.cuda.get_device_properties(0).gcnArchName if torch.cuda.is_available() else None
    import triton; r["triton"] = triton.__version__
    import unsloth.kernels.adam8bit_blockwise as ab
    r["ab_file"] = ab.__file__
    import bitsandbytes as bnb
    r["bnb_file"] = bnb.__file__; r["bnb_version"] = getattr(bnb, "__version__", None)
    bits, rows, cols, groups = {"adamw32_env": (32, 151936, 4096, 1), "adamw8_env": (8, 151936, 8192, 1),
                                "adamw32_groups": (32, 151936, 4096, 5)}[cell]
    dev = "cuda"
    torch.manual_seed(0)
    small = torch.nn.Parameter(torch.full((8192,), 0.5, device=dev, dtype=torch.bfloat16))
    big = torch.nn.Parameter(torch.full((rows, cols), 0.5, device=dev, dtype=torch.bfloat16))
    extra = [torch.nn.Parameter(torch.full((4096,), 0.5, device=dev, dtype=torch.bfloat16)) for _ in range(groups - 1)]
    cls = bnb.optim.AdamW8bit if bits == 8 else bnb.optim.AdamW32bit
    def opt_for(params_groups):
        return cls(params_groups, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    # 1. small weight first: compiles and caches the binary for these dtypes / alignment
    o1 = opt_for([{"params": [small]}] + [{"params": [e]} for e in extra])
    small.grad = torch.full_like(small, 0.25)
    for e in extra: e.grad = torch.full_like(e, 0.25)
    o1.step(); torch.cuda.synchronize()
    n_launchers_small = len(getattr(ab, "_LAUNCHERS", {}))
    # 2. the large weight, same route
    o2 = opt_for([{"params": [big]}] + [{"params": [e]} for e in extra])
    big.grad = torch.full_like(big, 0.25)
    for e in extra: e.grad = torch.full_like(e, 0.25)
    t = time.time(); o2.step(); torch.cuda.synchronize(); r["big_step_s"] = time.time() - t
    r["launchers_after_small"] = n_launchers_small
    r["launchers_after_big"] = len(getattr(ab, "_LAUNCHERS", {}))
    flat = big.detach().reshape(-1)
    first = flat[0].item()
    r["first"] = first; r["last"] = flat[-1].item()
    r["n_unchanged"] = int((flat == 0.5).sum().item())
    r["n_differ_from_first"] = int((flat != first).sum().item())
    st = o2.state[big]
    for k, v in st.items():
        if isinstance(v, torch.Tensor) and v.numel() == flat.numel():
            vf = v.reshape(-1).float()
            r[f"state_{k}_storage_bytes"] = v.untyped_storage().size()
            r[f"state_{k}_n_differ_from_first"] = int((vf != vf[0]).sum().item())
    r["big_storage_bytes"] = big.untyped_storage().size()
    r["small_changed"] = small.detach()[0].item() != 0.5
    r["ok"] = True
except Exception as e:
    import traceback
    r["error"] = f"{type(e).__name__}: {e}"; r["tb"] = traceback.format_exc()[-3000:]
save()
