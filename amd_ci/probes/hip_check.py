"""Does Windows let the 4-bit kernel for Radeon cards compile and run, and is its product right?  python hip_check.py OUT.json"""
import json, os, sys, time, traceback
R = {"ok": False}
try:
    import unsloth, torch, bitsandbytes as bnb
    from unsloth.kernels import nf4_rows_hip as H
    R.update(torch = torch.__version__, gpu = torch.cuda.get_device_name(0), arch = H._arch(0), stand_in = bool(getattr(bnb, "__unsloth_shim__", False)), cache = H._cache_folder(), kept_before = len(os.listdir(H._cache_folder())))
    F = bnb.functional; torch.manual_seed(0); R["runs"] = []
    for dtype in (torch.bfloat16, torch.float16):
        for rows in (1, 16, 128, 512):
            for nested in (False, True):
                w = torch.randn(2048, 1536, device = "cuda") * .02; x = torch.randn(rows, 1536, device = "cuda", dtype = dtype)
                q, st = F.quantize_4bit(w.to(dtype), quant_type = "nf4", compress_statistics = nested)
                n = H.STATS["calls"]; t = time.time(); y = H.nf4_linear(x, q, st); torch.cuda.synchronize(); first = time.time() - t
                assert y is not None and H.STATS["calls"] == n + 1, "the kernel did not run"
                W = F.dequantize_4bit(q, st); want = x.double() @ W.double().T; plain = x @ W.to(dtype).T
                rel = lambda a: float((a.double() - want).norm() / want.norm())
                R["runs"].append([str(dtype), rows, nested, round(first, 3), rel(y), rel(plain)]); assert rel(y) < 3 * max(rel(plain), 1e-3), R["runs"][-1]
    for kind in ("amdhip64", "hiprtc"): R[kind] = str(getattr(H._library(kind), "_name", ""))
    R["failed"] = str(H._FAILED); R["kept_after"] = len(os.listdir(H._cache_folder())); R["ok"] = not H._FAILED
except BaseException as e: R["error"] = f"{type(e).__name__}: {e}"[:1500]; R["tb"] = traceback.format_exc()[-3000:]
json.dump(R, open(sys.argv[1], "w"), indent = 1, default = str); print("RESULT", json.dumps(R, default = str)[:3000], flush = True); sys.exit(not R["ok"])
