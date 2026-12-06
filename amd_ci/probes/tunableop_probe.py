#!/usr/bin/env python3
"""Probe: this checkout's unsloth_zoo/rocm_tunableop.py on real ROCm torch 2.15 (bf16 LoRA-sized linears):
tune at one length, wildcard hits at other lengths, cached reuse, an interrupted run retuning, output vs default GEMM."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TORCH_SPEC = "torch==2.15.0"
INDEX = "https://download.pytorch.org/whl/rocm7.14"

WORKER = r'''
import json, os, sys, importlib.util
import torch
mod, table, steps, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
final = len(sys.argv) < 6
spec = importlib.util.spec_from_file_location("rt_under_test", mod)
rt = importlib.util.module_from_spec(spec); spec.loader.exec_module(rt)
torch.manual_seed(0)
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(1000, 1024)
        self.a = torch.nn.Linear(1024, 3072, bias = False)
        self.b = torch.nn.Linear(3072, 1024, bias = False)
    def forward(self, input_ids = None):
        return self.b(torch.nn.functional.silu(self.a(self.emb(input_ids))))
m = M().cuda().to(torch.bfloat16)
env = {"UNSLOTH_ROCM_TUNABLEOP": "1", "UNSLOTH_ROCM_TUNABLEOP_FILE": table}
ret = rt.install_tunableop(torch, m, env)
phase0 = dict(rt.TUNABLEOP_STATE)
losses = []
for L in steps:
    ids = torch.randint(0, 1000, (1, L), device = "cuda")
    loss = m(input_ids = ids).float().pow(2).mean()
    loss.backward()
    losses.append(loss.item())
torch.cuda.synchronize()
diff = None
if final:
    ids = torch.randint(0, 1000, (1, 1777), device = "cuda")
    with torch.no_grad():
        y1 = m(input_ids = ids).float()
        torch.cuda.tunable.enable(False)
        y0 = m(input_ids = ids).float()
    torch.cuda.synchronize()
    diff = (y1 - y0).abs().max().item() / max(y0.abs().max().item(), 1e-6)
res = dict(ret = ret, phase_after_install = phase0.get("phase"), state = dict(rt.TUNABLEOP_STATE),
           table_exists = os.path.isfile(table), partial_exists = os.path.isfile(table + ".partial"),
           wildcard_lines = sum("*" in l for l in open(table)) if os.path.isfile(table) else 0,
           rel_diff_vs_default = diff, losses = losses, torch = torch.__version__, hip = torch.version.hip,
           gpu = torch.cuda.get_device_name(), available = rt.available(torch))
json.dump(res, open(out, "w"))
'''


def venv_python(root: Path) -> str:
    vdir = root / "tunableop_torch215"
    py = vdir / "bin" / "python"
    if not py.exists():
        import shutil
        uv = shutil.which("uv")
        if uv:
            subprocess.run([uv, "venv", "-q", "--python", "3.12", str(vdir)], check = True)
            pip = [uv, "pip", "install", "-q", "--python", str(py), "--index-strategy", "unsafe-best-match"]
        else:
            subprocess.run([sys.executable, "-m", "venv", str(vdir)], check = True)
            pip = [str(py), "-m", "pip", "install", "-q"]
        subprocess.run(pip + [TORCH_SPEC, "numpy", "--index-url", INDEX, "--extra-index-url", "https://pypi.org/simple"],
                       check = True)
    return str(py)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    a, _ = ap.parse_known_args()
    obs = {"state": a.state}
    mod = Path(a.checkout) / "unsloth_zoo" / "rocm_tunableop.py"
    obs["module"] = mod.is_file()
    if obs["module"]:
        root = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
        try:
            py = venv_python(root)
        except Exception as e:
            obs["error"] = f"torch 2.15 venv: {e!r}"
            Path(a.out).write_text(json.dumps(obs), encoding = "utf-8")
            return 0
        work = Path(tempfile.mkdtemp(prefix = f"tunableop_{a.state}_", dir = root))
        worker = work / "worker.py"
        worker.write_text(WORKER, encoding = "utf-8")
        env = dict(os.environ, PYTORCH_TUNABLEOP_VERBOSE = "3")
        runs = {}
        def run(tag, table, steps, *extra):
            out, log = work / f"{tag}.json", work / f"{tag}.log"
            with open(log, "w", encoding = "utf-8") as fh:
                r = subprocess.run([py, str(worker), str(mod), str(table), steps, str(out), *extra], env = env,
                                   stdout = fh, stderr = subprocess.STDOUT, timeout = 3600)
            txt = log.read_text(encoding = "utf-8", errors = "replace")
            res = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"tail": txt[-3000:]}
            res["rc"] = r.returncode
            res["wildcard_hits_logged"] = txt.count("wildcard fallback hit")
            runs[tag] = res
        full, part = work / "full.csv", work / "part.csv"
        run("full_tune", full, "2000,2600,3100")
        run("full_cached", full, "2300,2900")
        run("interrupted", part, "2000", "nofinal")
        run("after_interrupt", part, "2000,2500")
        obs["runs"] = runs
    Path(a.out).write_text(json.dumps(obs), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
