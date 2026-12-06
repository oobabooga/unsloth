#!/usr/bin/env python3
"""Observes the GRPO kept-set head-gradient backward on the GPU: aten::mm.dtype calls, grads vs the dense backward."""
import argparse, json, os, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
args, _ = ap.parse_known_args()
if os.environ.get("KS_VENV_CHILD") != "1":
    import subprocess
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp")
    venv = work / "ks_venv"
    py = venv / "bin" / "python"
    log = open(work / "ks_venv_install.log", "a")
    if not (venv / "ok").exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check = True)
        pip = [str(py), "-m", "pip", "install", "-q", "--disable-pip-version-check"]
        subprocess.run([*pip, "--upgrade", "pip"], stdout = log, stderr = log)
        r1 = subprocess.run([*pip, "--index-url", "https://repo.amd.com/rocm/whl/gfx1151/", "torch"], stdout = log, stderr = log, env = dict(os.environ, PIP_CONFIG_FILE = os.devnull)).returncode
        tv = subprocess.run([str(py), "-c", "import torch;print(torch.__version__)"], capture_output = True, text = True).stdout.strip()
        (work / "ks_pins.txt").write_text(f"torch=={tv}\n", encoding = "utf-8")
        r2 = subprocess.run([*pip, "-c", str(work / "ks_pins.txt"), "unsloth_zoo", "--extra-index-url", "https://pypi.org/simple"], stdout = log, stderr = log).returncode
        if r1 == 0 and r2 == 0:
            (venv / "ok").write_text("1", encoding = "utf-8")
    env = dict(os.environ, KS_VENV_CHILD = "1")
    sys.exit(subprocess.run([str(py), os.path.abspath(__file__), *sys.argv[1:]], env = env).returncode)
obs = {"state": args.state}
try:
    stub = Path(os.environ.get("AMD_CI_WORK") or "/tmp") / "ks_stub"
    (stub / "unsloth").mkdir(parents = True, exist_ok = True)
    (stub / "unsloth" / "__init__.py").touch()
    sys.path.insert(0, str(stub))
    sys.path.insert(0, str(args.checkout.resolve()))
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    import torch
    obs.update(torch = torch.__version__, hip = getattr(torch.version, "hip", None),
               gpu_available = torch.cuda.is_available())
    import unsloth_zoo.rl_replacements as rr
    obs["zoo_file"] = rr.__file__
    obs["zoo_from_checkout"] = os.path.abspath(rr.__file__).startswith(str(args.checkout.resolve()))
    dev = "cuda"
    obs["arch"] = torch.cuda.get_device_properties(0).gcnArchName

    class Count(torch.utils._python_dispatch.TorchDispatchMode):
        def __init__(self):
            super().__init__(); self.n = {}
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            k = str(func); self.n[k] = self.n.get(k, 0) + 1
            return func(*args, **(kwargs or {}))

    cases = {}
    for dt in (torch.float16, torch.bfloat16):
        g = torch.Generator().manual_seed(35)
        V, H = 32000, 2048
        hidden = torch.randn(1, 64, H, generator = g).to(dev, dt)
        head = (torch.randn(V, H, generator = g) * 0.05).to(dev, dt)
        index = torch.randint(0, V, (1, 64), generator = g).to(dev)
        res = {}
        for mode in ("dense", "sparse"):
            os.environ["UNSLOTH_GRPO_KEPT_SET_SPARSE"] = "0" if mode == "dense" else "1"
            w = head.clone().requires_grad_(True)
            before = rr._GRPO_TRUNCATED_SUPPORT_STATS.get("kept_set_sparse_bwd", 0)
            out = rr.grpo_kept_set_logprobs(hidden, w, index, chunks = 4, support_top_k = 64)
            loss = out.float().sum()
            with Count() as c:
                loss.backward()
            torch.cuda.synchronize()
            times = []
            for _ in range(3):
                w.grad = None
                out = rr.grpo_kept_set_logprobs(hidden, w, index, chunks = 4, support_top_k = 64)
                l2 = out.float().sum(); torch.cuda.synchronize(); t = time.perf_counter()
                l2.backward(); torch.cuda.synchronize(); times.append(time.perf_counter() - t)
            res[mode] = dict(sparse_calls = rr._GRPO_TRUNCATED_SUPPORT_STATS.get("kept_set_sparse_bwd", 0) - before,
                             mm_dtype_calls = sum(v for k, v in c.n.items() if k.startswith("aten.mm.dtype")),
                             bwd_ms_median = sorted(times)[1] * 1e3,
                             grad = w.grad.float())
        d = res["dense"]["grad"]; s = res["sparse"]["grad"]
        cases[str(dt)] = dict(
            dense_sparse_calls = res["dense"]["sparse_calls"], sparse_sparse_calls = res["sparse"]["sparse_calls"],
            sparse_mm_dtype_calls = res["sparse"]["mm_dtype_calls"], dense_mm_dtype_calls = res["dense"]["mm_dtype_calls"],
            max_abs_diff = float((s - d).abs().max()), dense_absmax = float(d.abs().max()),
            finite = bool(torch.isfinite(s).all()),
            sparse_bwd_ms = res["sparse"]["bwd_ms_median"], dense_bwd_ms = res["dense"]["bwd_ms_median"])
    obs["cases"] = cases
except Exception:
    obs["error"] = traceback.format_exc()[-3000:]
args.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
