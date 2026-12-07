"""One process: the RDNA W8A8 kernel probe (prepare) time and rotq_rows at 4 vs 8 warps, from one Studio checkout,
under whichever Triton is first on sys.path. Bit-equality of 8 vs 4 warps. Observes only; JSON to --out."""
import argparse
import json
import os
import statistics
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--rounds", type = int, default = 3)
ap.add_argument("--reps", type = int, default = 30)
a = ap.parse_args()
sys.path.insert(0, a.backend)
res = {"platform": sys.platform, "errors": [], "rotq": [], "t0": time.time()}


def dump():
    res["elapsed_s"] = round(time.time() - res["t0"], 1)
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1)


def mark(what):
    print("RW_MARK", what, flush = True)


def loaded_hip():
    try:
        with open("/proc/self/maps", encoding = "utf-8") as f:
            for line in f:
                if "libamdhip64.so" in line:
                    return line.split()[-1]
    except Exception:  # noqa: BLE001
        return None
    return None


try:
    mark("import torch")
    import torch
    res["torch"], res["hip"] = torch.__version__, torch.version.hip
    torch.zeros(1, device = "cuda").sum().item()
    hip = loaded_hip()
    res["torch_libhip"] = hip
    if hip and not os.environ.get("TRITON_LIBHIP_PATH"):
        os.environ["TRITON_LIBHIP_PATH"] = hip  # the HIP runtime torch already loaded, not another copy
    mark(f"import triton (libhip {hip})")
    import triton
    res["triton"], res["triton_file"] = triton.__version__, triton.__file__
    dev = torch.device("cuda", 0)
    res["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    mark(f"triton {triton.__version__} {triton.__file__}")
    from core.inference import diffusion_native_w8a8_rdna as R
    from core.inference.diffusion_convrot import build_convrot_hadamard
    res["module_file"] = R.__file__
    torch.zeros(1, device = dev).sum().item()  # HIP context outside the timed probe
    t = time.perf_counter()
    mark("prepare")
    res["prepare"] = R.prepare(dev)
    res["prepare_s"] = round(time.perf_counter() - t, 3)
    res["state"] = R.state()
    res["rotq_warps_shipped"] = (R._rotq_warps_for(dev) if hasattr(R, "_rotq_warps_for") else R._rotq_warps())
    res["cfg_rotq"] = list(R._CFG["rotq"])
except Exception:  # noqa: BLE001
    res["errors"].append(traceback.format_exc()[-2500:])
    dump()
    sys.exit(1)
dump()
kern = R._kernels()


def bench(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(a.reps):
        s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def launch(x2, warps, h):
    m, k = x2.shape
    bm0, bk, _w, stages = R._CFG["rotq"]
    g, ng, bm, rows = R._rotq_tile(k, 256)
    q = torch.empty((m, k), device = x2.device, dtype = torch.int8)
    s = torch.empty((m, 1), device = x2.device, dtype = torch.float32)
    R._launch_rotq(kern, x2, h, q, s, m, ng, g, bm, bk, rows, 256, warps, stages)
    return q, s


# FLUX.3 klein hidden 3072 / MLP 9216 (4096 image + 80 text tokens, x2 for CFG); Qwen-Image-2.1 4096 / 12288.
SHAPES = [(4176, 3072), (4176, 9216), (8352, 3072), (8352, 9216), (4176, 4096), (4176, 12288)]
for m, k in SHAPES:
    row = {"M": m, "K": k}
    try:
        torch.manual_seed(0)
        x = torch.randn(m, k, device = dev, dtype = torch.bfloat16) * 3
        x[::97] *= 40
        h = build_convrot_hadamard(256, device = dev, dtype = torch.bfloat16)
        q4, s4 = launch(x, 4, h)
        q8, s8 = launch(x, 8, h)
        row["q_equal"], row["s_equal"] = bool(torch.equal(q4, q8)), bool(torch.equal(s4, s8))
        qs, ss = R._rotq_launch(x, 256)  # the shipped path, at this tree's warps
        row["shipped_q_equal"] = bool(torch.equal(qs, q4)) and bool(torch.equal(ss, s4))
        w4, w8, sh = [], [], []
        for _ in range(a.rounds):  # ABAB on one tensor
            w4.append(bench(lambda: launch(x, 4, h)))
            w8.append(bench(lambda: launch(x, 8, h)))
            sh.append(bench(lambda: R._rotq_launch(x, 256)))
        row["w4_ms"], row["w8_ms"] = [round(v, 4) for v in w4], [round(v, 4) for v in w8]
        row["shipped_ms"] = [round(v, 4) for v in sh]
        row["ratio_8_over_4"] = round(statistics.median(w8) / statistics.median(w4), 4)
        del x
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        row["error"] = traceback.format_exc()[-1500:]
    res["rotq"].append(row)
    dump()
res["done"] = True
dump()
