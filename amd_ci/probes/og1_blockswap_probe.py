#!/usr/bin/env python3
"""Observe-only diagnostic: does Unsloth block swap (offload_layers: host-RAM tier with prefetch, and the read-only
disk tier incl. in-place GGUF reads) run on ROCm gfx1151?

Runs only at the `head` state (zoo main d61e3b39b + a no-op marker file; base records `skipped`). Steps:
 1. clone unsloth at the pinned SHA (Core under test), first on PYTHONPATH with the state's zoo tree;
 2. zoo pytest, one process per file, the requested block swap files, plus test_block_swap_prefetch.py again with
    UNSLOTH_OFFLOAD_STATS=1 (its copy-count tests skip without it), plus the other GPU-touching block swap files;
 3. download unsloth/gemma-4-E2B-it-GGUF gemma-4-E2B-it-UD-IQ2_M.gguf and run og1_cell.py three times through
    og1_bypass_cell.py (unified-memory guard rebound to False in ALL arms, so arms differ only in offload):
    a = offload_layers 0, b = offload_layers N (host tier), c = N with UNSLOTH_OFFLOAD_HOST_LIMIT tiny and
    UNSLOTH_OFFLOAD_DISK_INPLACE=1 (disk tier, in-place reads from the GGUF).
JSON via --out; logs under <state>_artifacts/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zoo_venv  # noqa: E402

UNSLOTH_SHA = "46e00bfc88e12289655ca56e1d33a07683900507"
REQ_TESTS = ["tests/test_block_swap.py", "tests/test_block_swap_prefetch.py", "tests/test_block_swap_disk.py",
             "tests/test_block_swap_disk_inplace.py", "tests/test_block_swap_disk_inplace_gguf.py"]
EXTRA_TESTS = ["tests/test_block_swap_cuda_error.py", "tests/test_block_swap_adapter_save.py",
               "tests/test_block_swap_disk_ram_codec.py", "tests/test_block_swap_disk_stripe.py",
               "tests/test_block_swap_disk_decode_pump.py", "tests/test_block_swap_pending_backward.py",
               "tests/test_block_swap_shared_slots.py", "tests/test_block_swap_packed_companions.py",
               "tests/test_hip_bf16_offload_dtype.py"]
REPO, FILE = "unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-UD-IQ2_M.gguf"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--work", type = Path, default = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp") / "og1work")
    ap.add_argument("--n", type = int, default = 17)
    ap.add_argument("--steps", type = int, default = 20)
    ap.add_argument("--host-limit", default = "256MB")
    args = ap.parse_args()
    args.out = args.out.resolve()
    obs: dict = {"state": args.state, "checkout": args.checkout}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    if args.state != "head":
        obs["skipped"] = "the block swap diagnostic runs once, at head"
        dump()
        return 0
    art = args.out.parent / f"{args.state}_artifacts"
    art.mkdir(parents = True, exist_ok = True)
    work = args.work.resolve()
    work.mkdir(parents = True, exist_ok = True)
    py = sys.executable
    p = subprocess.run([py, "-c", zoo_venv.ENV_CODE], capture_output = True, text = True)
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    obs["env"] = json.loads(line[5:]) if line else {"error": (p.stderr or "")[-1500:]}
    dump()

    # 1. pinned unsloth
    usrc = work / "unsloth_src"
    log = art / "clone.log"
    if usrc.exists():
        shutil.rmtree(usrc, ignore_errors = True)
    rc1 = zoo_venv.sh(["git", "clone", "-q", "--filter=blob:none", "https://github.com/unslothai/unsloth.git", str(usrc)], log, timeout = 900)
    rc2 = zoo_venv.sh(["git", "-C", str(usrc), "checkout", "-q", UNSLOTH_SHA], log, timeout = 600)
    head = subprocess.run(["git", "-C", str(usrc), "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
    obs["unsloth_clone"] = {"rc": [rc1, rc2], "head": head, "ok": head == UNSLOTH_SHA}
    dump()

    # 2. zoo pytest (state env: the zoo checkout first on PYTHONPATH, UNSLOTH_IS_PRESENT=1)
    obs["zoo_import"] = zoo_venv.zoo_import(py, args.checkout)
    obs["pytest_req"] = zoo_venv.run_pytest_per_file(py, args.checkout, REQ_TESTS, art, "req", 1800)
    dump()
    os.environ["UNSLOTH_OFFLOAD_STATS"] = "1"
    obs["pytest_prefetch_stats"] = zoo_venv.run_pytest_per_file(py, args.checkout, ["tests/test_block_swap_prefetch.py"], art, "stats", 1200)
    os.environ.pop("UNSLOTH_OFFLOAD_STATS", None)
    dump()
    obs["pytest_extra"] = zoo_venv.run_pytest_per_file(py, args.checkout, EXTRA_TESTS, art, "extra", 1200)
    dump()

    # 2b. compiled-vs-eager control for test_compiled_layers_match_eager_with_swap (with / without BlockSwap)
    ctl = art / "compile_ctl.json"
    obs["compile_ctl_rc"] = zoo_venv.sh([py, str(HERE / "og1_compile_ctl.py"), args.checkout, str(ctl)], art / "compile_ctl.log",
                                        timeout = 900, env = zoo_venv.state_env(args.checkout), cwd = args.checkout)
    try:
        obs["compile_ctl"] = json.loads(ctl.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        obs["compile_ctl"] = {"error": repr(e), "log": (art / "compile_ctl.log").read_text(errors = "replace")[-2000:]}
    dump()

    # 3. GGUF LoRA arms. unsloth needs the `gguf` package for gguf_file loads; the zoo profile venv lacks it
    # (run 48222361317: ImportError in unsloth/_gguf_load.py require_gguf_package). This job's own venv only.
    obs["gguf_pip_rc"] = zoo_venv.sh([py, "-m", "pip", "install", "-q", "gguf>=0.10.0"], art / "gguf_pip.log", timeout = 900)
    gdir = work / "gguf"
    gdir.mkdir(exist_ok = True)
    t = time.time()
    dl = subprocess.run([py, "-c", "import sys; from huggingface_hub import hf_hub_download as h; "
                         "print('AMDCI' + h(sys.argv[1], sys.argv[2], local_dir = sys.argv[3]))", REPO, FILE, str(gdir)],
                        capture_output = True, text = True, timeout = 1800, env = zoo_venv.state_env(args.checkout))
    line = next((ln for ln in (dl.stdout or "").splitlines() if ln.startswith("AMDCI")), None)
    gguf = line[5:] if line else None
    obs["download"] = {"path": gguf, "s": round(time.time() - t, 1), "bytes": os.path.getsize(gguf) if gguf else None,
                       "error": None if gguf else (dl.stdout + dl.stderr)[-2000:]}
    try:
        obs["gguf_fs"] = subprocess.run(["df", "-T", str(gdir)], capture_output = True, text = True).stdout
    except Exception as e:  # noqa: BLE001
        obs["gguf_fs"] = repr(e)
    dump()
    if not gguf:
        return 0
    arms = {
        "a_off": ("0", {}),
        "b_host": (str(args.n), {}),
        "c_disk": (str(args.n), {"UNSLOTH_OFFLOAD_HOST_LIMIT": args.host_limit, "UNSLOTH_OFFLOAD_DISK_INPLACE": "1",
                                 "UNSLOTH_OFFLOAD_DISK_DIR": str(work / "spill")}),
    }
    (work / "spill").mkdir(exist_ok = True)
    obs["arms"] = {}
    for name, (n, extra) in arms.items():
        res = art / f"cell_{name}.json"
        byp = art / f"bypass_{name}.json"
        clog = art / f"cell_{name}.log"
        env = zoo_venv.state_env(args.checkout, {"OG1_UNSLOTH": str(usrc), "OG1_ZOO": args.checkout,
                                                 "UNSLOTH_OFFLOAD_STATS": "1", "GT2_CELL_ONLINE": "1", "UNSLOTH_FORCE_UMA": "0",
                                                 "PYTHONUNBUFFERED": "1", **extra})
        env["PYTHONPATH"] = os.pathsep.join(x for x in [os.environ.get("AMD_CI_AUDIT_SITE"), str(usrc), env.get("PYTHONPATH")] if x)
        cmd = [py, "-u", str(HERE / "og1_bypass_cell.py"), "--bypass-out", str(byp), "--",
               "--gguf", gguf, "--out", str(res), "--steps", str(args.steps), "--offload", n, "--no-gen"]
        t = time.time()
        rc = zoo_venv.sh(cmd, clog, timeout = 2700, env = env, cwd = str(work))
        rec = {"cmd": " ".join(cmd), "env_extra": extra, "offload": n, "rc": rc, "wall_s": round(time.time() - t, 1)}
        for k, f in (("cell", res), ("bypass", byp)):
            try:
                rec[k] = json.loads(f.read_text(encoding = "utf-8"))
            except Exception as e:  # noqa: BLE001
                rec[k + "_error"] = repr(e)
        rec["log_tail"] = clog.read_text(encoding = "utf-8", errors = "replace")[-6000:] if clog.is_file() else ""
        obs["arms"][name] = rec
        dump()
        shutil.rmtree(work / "spill", ignore_errors = True)
        (work / "spill").mkdir(exist_ok = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
