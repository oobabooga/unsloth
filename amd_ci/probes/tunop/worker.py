"""One fresh process: Studio's TunableOp install_for_pipe from --backend, then every TN GEMM of both shipped tables
as F.linear on seeded bf16 inputs; per-shape sha256 of the output bytes or the error. JSON to --out."""
import argparse, hashlib, json, os, sys, tempfile, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
res = {"env_tunableop": os.environ.get("UNSLOTH_DIFFUSION_ROCM_TUNABLEOP"), "shapes": [], "errors": []}


def dump():
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)


os.environ["UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR"] = tempfile.mkdtemp(prefix="tunop_cache_")
sys.path.insert(0, a.backend)
import torch
import torch.nn.functional as F
res.update(torch=torch.__version__, hip=torch.version.hip, platform=sys.platform,
           arch=torch.cuda.get_device_properties(0).gcnArchName)
try:
    from core.inference import diffusion_rocm_tunableop as T
    res["module_file"] = T.__file__
    res["module_from_checkout"] = os.path.abspath(T.__file__).startswith(os.path.abspath(a.backend))
    res["has_table_os_gate"] = hasattr(T, "_TABLE_OS")
    res["eligible"] = list(T.eligible())
    pipe = type("P", (), {})()
    pipe.transformer = torch.nn.Linear(8, 8)

    class L:
        def info(self, *x):
            res.setdefault("log", []).append(x[0] % x[1:] if len(x) > 1 else x[0])
        warning = info
    res["installed"] = bool(T.install_for_pipe(pipe, logger=L()))
    res["state"] = {k: (v if isinstance(v, (bool, int, str, type(None))) else str(v)) for k, v in T._STATE.items()
                    if k in ("active", "written", "file", "tune")}
    try:
        res["validators"] = dict(torch.cuda.tunable.get_validators() or ())
        res["tunable_enabled"] = torch.cuda.tunable.is_enabled()
    except Exception as e:  # noqa
        res["validators"] = repr(e)
    tabs = sorted(T._TABLE_DIR.glob("gfx1151_*.csv"))
    shapes = []
    for p in tabs:
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split(",")
            if len(parts) >= 2 and parts[0] == "GemmTunableOp_BFloat16_TN" and parts[1].startswith("tn_"):
                m, n, k = (int(x) for x in parts[1].split("_")[1:4])
                if (m, n, k) not in [s[:3] for s in shapes]:
                    shapes.append((m, n, k, p.name))
except Exception:
    res["errors"].append(traceback.format_exc()[-2000:])
    dump()
    sys.exit(0)
dump()
for m, n, k, table in shapes:
    # TunableOp TN m n k: F.linear(x [n, k], w [m, k]) -> out [n, m]
    row = {"m": m, "n": n, "k": k, "table": table}
    try:
        g = torch.Generator(device="cpu").manual_seed(m * 1000003 + n * 1009 + k)
        x = torch.randn(n, k, generator=g).to(torch.bfloat16).cuda()
        w = (torch.randn(m, k, generator=g) * 0.02).to(torch.bfloat16).cuda()
        y = F.linear(x, w)
        torch.cuda.synchronize()
        row["sha"] = hashlib.sha256(y.cpu().view(torch.int16).numpy().tobytes()).hexdigest()[:24]
    except Exception as e:  # noqa
        row["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    res["shapes"].append(row)
    dump()
try:
    res["results_after"] = len(torch.cuda.tunable.get_results() or ())
except Exception:
    pass
dump()
