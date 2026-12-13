#!/usr/bin/env python3
"""Probe: install this checkout's pinned MXC into one Studio home shared by every state (base installs,
head upgrades over it), then time sandboxed Python tool calls per backend and try writes outside the
workdir. Observes only; criteria/mxc_upgrade_perf.py judges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEPS = ["pytest<9.2", "structlog", "filelock", "psutil", "huggingface_hub", "httpx", "pydantic",
        "fastapi", "pyjwt"]

_CHILD = r'''
import json, os, statistics, sys, time, uuid
from pathlib import Path
backend_dir, result_path, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, backend_dir)
os.chdir(backend_dir)
from core.inference import tools, mxc_runtime
res = {"pin": None, "backends": {}, "escape": {}, "errors": []}
try:
    res["pin"] = mxc_runtime.selected_pin().version
except Exception as e:
    res["errors"].append(f"pin: {e!r}")
try:
    import core.inference.mxc_ffi_backend as ffi
    has_ffi = (mxc_runtime._expected_architecture(), "ffi") in mxc_runtime.selected_pin().artifacts
except ImportError:
    ffi, has_ffi = None, False
backends = ["cli", "ffi"] if has_ffi else ["cli"]
dispatched = []
if ffi is not None:
    real = ffi.spawn
    def track(*a):
        dispatched.append(1)
        return real(*a)
    ffi.spawn = track
def use(b):
    if b == "ffi":
        os.environ["UNSLOTH_MXC_BACKEND"] = "ffi"
    else:
        os.environ.pop("UNSLOTH_MXC_BACKEND", None)
def call(b, code, session):
    use(b)
    before = len(dispatched)
    t = time.perf_counter()
    out = tools._python_exec(code, None, 60, session, tool_execution_mode="required")
    ms = (time.perf_counter() - t) * 1000
    rec = tools._last_tool_execution_record
    return out, ms, {"backend": getattr(rec, "backend", None), "cleanup": getattr(rec, "cleanup_status", None),
                     "status": getattr(rec, "execution_status", None), "ffi": len(dispatched) > before}
for b in backends:
    res["backends"][b] = {"ms": [], "records": [], "outputs_ok": 0}
for r in range(rounds):
    order = backends if r % 2 == 0 else backends[::-1]
    for b in order:
        try:
            out, ms, rec = call(b, "print('bench-ok')", f"__LOCALID_bench_{b}")
            d = res["backends"][b]
            d["ms"].append(round(ms, 1)); d["records"].append(rec)
            d["outputs_ok"] += "bench-ok" in out
        except Exception as e:
            res["errors"].append(f"{b} round {r}: {e!r}")
outside = Path(os.environ["MXC_PROBE_OUTSIDE"]); outside.mkdir(parents=True, exist_ok=True)
for b in backends:
    tag = uuid.uuid4().hex
    targets = {"sibling": outside / f"escape-{tag}.txt", "profile": Path.home() / f"unsloth-escape-{tag}.txt",
               "runtime": mxc_runtime._installed_package_root() / f"escape-{tag}.txt"}
    code = ("open('inside.txt','w').write('ok'); print('in-workdir')\n"
            f"for n, p in {[(n, str(p)) for n, p in targets.items()]!r}:\n"
            "    try:\n        open(p,'w').write('x'); print(n,'WROTE')\n"
            "    except OSError as e:\n        print(n,'denied',type(e).__name__)\n")
    try:
        out, ms, rec = call(b, code, f"__LOCALID_escape_{b}")
        leaked = [n for n, p in targets.items() if p.exists()]
        for p in targets.values():
            p.unlink(missing_ok=True)
        res["escape"][b] = {"leaked": leaked, "control": "in-workdir" in out, "record": rec, "output": out[-600:]}
    except Exception as e:
        res["escape"][b] = {"error": repr(e)}
json.dump(res, open(result_path, "w"), indent=2)
'''


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--rounds", type = int, default = 12)
    args = ap.parse_args()
    obs: dict = {"platform": sys.platform}
    if sys.platform != "win32":
        obs["error"] = "Windows only"
        args.out.write_text(json.dumps(obs), encoding = "utf-8")
        return 0
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *DEPS], check = False)
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ["RUNNER_TEMP"]) / "mxc-upgrade"
    home = work / "home"
    arch = "windows-arm64" if os.environ.get("PROCESSOR_ARCHITECTURE") == "ARM64" else "windows-x86_64"
    install_dir = home / "mxc-runtime" / arch
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = str(home), PYTHONUTF8 = "1")
    env.pop("UNSLOTH_MXC_BACKEND", None)
    obs["preinstalled"] = {"wxc": _sha(install_dir / "wxc-exec.exe"), "ffi": _sha(install_dir / "mxc_ffi.dll")}
    t = time.perf_counter()
    proc = subprocess.run([sys.executable, str(args.checkout / "studio" / "install_mxc_prebuilt.py"),
                           "--install-dir", str(install_dir)], env = env, capture_output = True,
                          text = True, encoding = "utf-8", errors = "replace")
    obs["install"] = {"rc": proc.returncode, "seconds": round(time.perf_counter() - t, 2),
                      "output": (proc.stdout + proc.stderr)[-1500:],
                      "wxc": _sha(install_dir / "wxc-exec.exe"), "ffi": _sha(install_dir / "mxc_ffi.dll"),
                      "prep": (install_dir / "wxc-host-prep.exe").is_file()}
    result = args.out.with_name(f"bench_{args.state}.json")
    env["MXC_PROBE_OUTSIDE"] = str(work / f"outside-{args.state}")
    t = time.perf_counter()
    child = subprocess.run([sys.executable, "-c", _CHILD, str(args.checkout / "studio" / "backend"),
                            str(result), str(args.rounds)], env = env, capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = 1800)
    obs["bench_rc"] = child.returncode
    obs["bench_seconds"] = round(time.perf_counter() - t, 1)
    obs["bench_log"] = (child.stdout + child.stderr)[-3000:]
    if result.is_file():
        obs["bench"] = json.loads(result.read_text(encoding = "utf-8"))
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
