#!/usr/bin/env python3
"""Observes, per state, the gfx1151 MoE grouped GEMM tiles in two torch envs: the job's own (Triton 3.6)
and torch 2.14.1+rocm7.2 (Triton 3.8), built once per job under $RUNNER_TEMP. moe_tiles_inner.py does
the work in each env; this writes {"envs": {name: obs}}."""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PT214 = "torch==2.14.1+rocm7.2"


def build_venv(root: Path) -> tuple[str | None, str]:
    py = root / "bin" / "python"
    marker = root / ".ready"
    if marker.exists():
        return str(py), "cached"
    log = []
    for cmd in ([sys.executable, "-m", "venv", str(root)],
                [str(py), "-m", "pip", "install", "-q", "--upgrade", "pip"],
                [str(py), "-m", "pip", "install", "-q", PT214, "numpy", "pandas",
                 "--index-url", "https://download.pytorch.org/whl/rocm7.2",
                 "--extra-index-url", "https://pypi.org/simple"]):
        p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "", "PIP_CONSTRAINT": "", "PIP_CONFIG_FILE": os.devnull})
        log.append(f"$ {' '.join(cmd[:4])} rc={p.returncode} {p.stderr[-800:]}")
        if p.returncode:
            return None, "\n".join(log)
    marker.write_text("ok")
    return str(py), "\n".join(log)


def run_inner(py: str, checkout: str, out: Path) -> dict:
    p = subprocess.run([py, str(HERE / "moe_tiles_inner.py"), checkout, str(out)],
                       capture_output=True, text=True, timeout=3600,
                       env={**os.environ, "TRITON_CACHE_DIR": str(out.parent / f"triton_cache_{out.stem}")})
    try:
        obs = json.loads(out.read_text(encoding="utf-8"))
    except Exception as e:
        obs = {"inner_error": f"no output ({e})"}
    obs["inner_rc"] = p.returncode
    obs["inner_stderr_tail"] = p.stderr[-3000:]
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    work = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "pr21926"
    work.mkdir(parents=True, exist_ok=True)
    envs = {"job": run_inner(sys.executable, a.checkout, work / f"{a.state}_job.json")}
    py, log = build_venv(work / "venv_pt214")
    envs["pt214"] = run_inner(py, a.checkout, work / f"{a.state}_pt214.json") if py else {"inner_error": "venv build failed", "log": log}
    a.out.write_text(json.dumps({"state": a.state, "checkout": a.checkout, "envs": envs}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
