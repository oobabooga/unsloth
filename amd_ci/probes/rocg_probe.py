#!/usr/bin/env python3
"""ROCG probe: block CUDA graph auto mode on ROCm (gfx1151), base vs head. Observes only.

Each cell is its own process (rocg_cell.py). Two torch tracks: "t211" = the Studio venv's torch (AMD gfx1151
index), "t213" = a venv holding AMD's multi-arch torch 2.13 (auto mode's torch floor) whose site-packages
fall back to the Studio venv for everything else. unsloth-zoo is cloned at --zoo-sha and goes after the
state's checkout on PYTHONPATH. Optional pytest files run on the t213 track (and t211 with --pytest-t211).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = os.name == "nt"
Q06 = "unsloth/Qwen3-0.6B"
L1B = "unsloth/Llama-3.2-1B-Instruct"
OFF = {"UNSLOTH_BLOCK_CUDAGRAPHS": "0"}
ON = {"UNSLOTH_BLOCK_CUDAGRAPHS": "1"}
AUTO = {"UNSLOTH_BLOCK_CUDAGRAPHS": "auto"}
# name -> (track, cell argv, env, states)
B, H, BH = ("base",), ("head",), ("base", "head")


def _flow(tag, track, argv):
    return {
        f"{tag}_off": (track, argv, OFF, H),
        f"{tag}_auto": (track, argv, AUTO, BH),
        f"{tag}_on": (track, argv, ON, H),
        f"{tag}_auto_rep": (track, argv, AUTO, BH),
        f"{tag}_off_rep": (track, argv, OFF, H),
    }


S = ["--bs", "2", "--len", "256", "--steps", "40"]
CELLS = {}
CELLS.update(_flow("t213_q06", "t213", ["--model", Q06, "--quant", "16", *S]))
CELLS.update(_flow("t213_q06q4", "t213", ["--model", Q06, "--quant", "4", *S]))
CELLS.update(_flow("t213_l1b", "t213", ["--model", L1B, "--quant", "16", *S]))
CELLS.update(_flow("t213_l1bq4", "t213", ["--model", L1B, "--quant", "4", *S]))
CELLS.update(_flow("t213_q06big", "t213", ["--model", Q06, "--quant", "16", "--bs", "4", "--len", "1024",
                                           "--steps", "30"]))
CELLS.update(_flow("t213_q06t", "t213", ["--model", Q06, "--quant", "16", "--bs", "1", "--len", "64", "--steps", "40"]))
CELLS.update(_flow("t213_q06m", "t213", ["--model", Q06, "--quant", "16", "--bs", "1", "--len", "128", "--steps", "40"]))
CELLS.update(_flow("t213_l1bt", "t213", ["--model", L1B, "--quant", "16", "--bs", "1", "--len", "64", "--steps", "40"]))
CELLS.update(_flow("t211_q06", "t211", ["--model", Q06, "--quant", "16", *S]))
MOE = ["--model", Q06, "--moe-build", "{OUT}/moe_ckpt", "--moe-layers", "4", "--quant", "4", "--bs", "2", "--len",
       "1024", "--steps", "20"]
MOE16 = [a if a != "4" or i != MOE.index("--quant") + 1 else "16" for i, a in enumerate(MOE)]
CELLS.update({
    "moe_tri": ("t211", MOE, {}, BH),
    "moe_tri_inside": ("t211", MOE, {"UNSLOTH_BLOCK_MOE": "inside"}, H),
    "moe_tri_kb0": ("t211", MOE, {"UNSLOTH_MOE_GC_KEEP_BASE": "0"}, H),
    "moe_gmm": ("t211", MOE, {"UNSLOTH_MOE_BACKEND": "grouped_mm"}, H),
    "moe_gmm_kb0": ("t211", MOE, {"UNSLOTH_MOE_BACKEND": "grouped_mm", "UNSLOTH_MOE_GC_KEEP_BASE": "0"}, H),
    "moe_tri_rep": ("t211", MOE, {}, BH),
    "moe16_tri": ("t211", MOE16, {}, H),
    "moe16_gmm": ("t211", MOE16, {"UNSLOTH_MOE_BACKEND": "grouped_mm"}, H),
    "moe16_tri_b": ("t211", MOE16, {}, BH),
    "moe_tri_pin": ("t211", MOE, {"UNSLOTH_MOE_RECOMPUTE": "0"}, BH),
    "moe_tri_gc0": ("t211", MOE, {"UNSLOTH_GC_KEEP_LAYERS": "0"}, BH),
    "moe_tri_gc0_rep": ("t211", MOE, {"UNSLOTH_GC_KEEP_LAYERS": "0"}, BH),
    "moe_tri_rc1_gc0": ("t211", MOE, {"UNSLOTH_GC_KEEP_LAYERS": "0", "UNSLOTH_MOE_RECOMPUTE": "1"}, H),
    "moe_tri_rc1": ("t211", MOE, {"UNSLOTH_MOE_RECOMPUTE": "1"}, BH),
    "moe_tri_rc1_rep": ("t211", MOE, {"UNSLOTH_MOE_RECOMPUTE": "1"}, BH),
    "moe_tri_rc1_gc0b": ("t211", MOE, {"UNSLOTH_GC_KEEP_LAYERS": "0", "UNSLOTH_MOE_RECOMPUTE": "1"}, BH),
    "moe_tri_long_rc1": ("t211", [a if a not in ("2", "1024") else {"2": "1", "1024": "4096"}[a] for a in MOE],
                         {"UNSLOTH_MOE_RECOMPUTE": "1"}, BH),
    "moe_tri_long": ("t211", [a if a not in ("2", "1024") else {"2": "1", "1024": "4096"}[a] for a in MOE], {}, BH),
})
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32", "UNSLOTH_BLOCK_CUDAGRAPHS", "UNSLOTH_BLOCK_COMPILE",
         "UNSLOTH_MOE_BACKEND", "UNSLOTH_GC_KEEP_LAYERS", "UNSLOTH_BLOCK_CUDAGRAPHS_ROCM",
         "UNSLOTH_BLOCK_CPP_WRAPPER", "UNSLOTH_BLOCK_MOE", "UNSLOTH_MOE_GC_KEEP_BASE", "UNSLOTH_MOE_RECOMPUTE")


def sh(cmd, log: Path, cwd = None, timeout = 3600, env = None):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode("utf-8"))
        fh.flush()
        try:
            return subprocess.run(cmd, cwd = cwd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout,
                                  env = env).returncode
        except Exception as e:  # noqa: BLE001
            fh.write(f"{e!r}\n".encode("utf-8"))
            return repr(e)


def venv_python(d: Path) -> Path:
    return d / ("Scripts/python.exe" if WIN else "bin/python")


def build_t213(out_dir: Path, base_python: str, spec: str, index: str, obs: dict) -> str | None:
    """A venv with the torch spec; the Studio venv's site-packages follow it (site.addsitedir in a .pth)."""
    dest = out_dir / "venv_t213"
    log = out_dir / "venv_t213.log"
    py = venv_python(dest)
    if not py.exists():
        hc = HERE.parent / "lib" / "host_cache.py"
        # The job pins the Studio torch family (PIP_CONSTRAINT / UV_CONSTRAINT): not for this venv.
        benv = {k: v for k, v in os.environ.items() if k not in ("PIP_CONSTRAINT", "UV_CONSTRAINT")}
        rc = sh([base_python, str(hc), "torch-venv", "--python", base_python, "--dest", str(dest), "--index", index,
                 "--extra-index", "https://pypi.org/simple", "--spec", spec], log, env = benv)
        obs["t213_build_rc"] = rc
        if not py.exists():
            return None
    studio_sp = sysconfig.get_paths()["purelib"]
    sp = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                        capture_output = True, text = True).stdout.strip()
    pth = Path(sp) / "zz_rocg_studio.pth"
    pth.write_text(f"import site; site.addsitedir({studio_sp!r})\n", encoding = "utf-8")
    chk = subprocess.run([str(py), "-c", "import torch, transformers, peft, trl; print(torch.__version__, "
                          "torch.version.hip, torch.cuda.is_available(), torch.__file__)"],
                         capture_output = True, text = True)
    obs["t213_check"] = (chk.stdout + chk.stderr)[-1500:]
    return str(py)


def make_env(checkout: str, zoo: str, extra: dict) -> dict:
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    if checkout not in pp.split(os.pathsep):
        pp = checkout + (os.pathsep + pp if pp else "")
    env["PYTHONPATH"] = pp + os.pathsep + zoo
    for k in CLEAR:
        env.pop(k, None)
    env["UNSLOTH_IS_PRESENT"] = "1"
    env.update(extra)
    return env


def run_cell(name, python, env, out_dir: Path, state: str) -> dict:
    track, argv, extra = CELLS[name][:3]
    out, log = out_dir / f"cell_{state}_{name}.json", out_dir / f"cell_{state}_{name}.log"
    argv = [a.replace("{OUT}", str(out_dir)) for a in argv]
    cmd = [python, "-u", "-X", "faulthandler", str(HERE / "rocg_cell.py"), "--out", str(out), *argv]
    e = dict(env)
    e.update(extra)
    e["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{state}_{name}")
    with open(log, "wb") as fh:
        try:
            rc = subprocess.run(cmd, cwd = str(out_dir), env = e, stdout = fh, stderr = subprocess.STDOUT,
                                timeout = 1500).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec: dict = {"rc": rc, "track": track}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as ex:  # noqa: BLE001
            rec["parse_error"] = repr(ex)
    else:
        rec["missing_output"] = True
    rec["log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-2500:]
    return rec


def run_pytest(root, tests, tag, env, out_dir: Path, state, python, timeout) -> dict:
    present = [t for t in tests if (Path(root) / t).exists()]
    obs: dict = {"selected": present, "absent_at_this_state": [t for t in tests if t not in present]}
    if not present:
        return obs
    junit = out_dir / f"junit_{state}_{tag}.xml"
    cmd = [python, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider", "-o", "addopts=",
           "--continue-on-collection-errors", f"--junitxml={junit}", *present]
    try:
        p = subprocess.run(cmd, cwd = root, env = env, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = timeout)
        rc, out, err = p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as exc:
        so = exc.stdout
        rc, out, err = -1, (so.decode("utf-8", "replace") if isinstance(so, bytes) else (so or "")), "TimeoutExpired"
    (out_dir / f"pytest_{state}_{tag}.log").write_text(out + "\n--- stderr ---\n" + err, encoding = "utf-8")
    obs.update(rc = rc, tail = out[-3000:])
    passed, failed, skipped, msgs = [], [], {}, {}
    if junit.is_file():
        for tc in ET.parse(junit).getroot().iter("testcase"):
            tid = f"{tc.get('classname')}::{tc.get('name')}"
            kinds = {c.tag: c for c in tc}
            if "failure" in kinds or "error" in kinds:
                failed.append(tid)
                k = kinds.get("failure", kinds.get("error"))
                msgs[tid] = ((k.get("message") or "") + "\n" + (k.text or "")[-1000:])[:1400]
            elif "skipped" in kinds:
                skipped[tid] = (kinds["skipped"].get("message") or "")[:200]
            else:
                passed.append(tid)
    obs.update(passed = sorted(passed), failed = sorted(failed), skipped = skipped, fail_msgs = msgs,
               n_passed = len(passed), n_failed = len(failed), n_skipped = len(skipped))
    return obs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--zoo-head-patch", default = "", help = "diff (beside this probe) applied to the head zoo")
    ap.add_argument("--zoo-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--cells", default = "")
    ap.add_argument("--t213-spec", default = "torch[device-gfx1151]==2.13.0+rocm7.14.0 "
                                               "torchvision[device-gfx1151]==0.28.0+rocm7.14.0")
    ap.add_argument("--t213-index", default = "https://repo.amd.com/rocm/whl-multi-arch/")
    ap.add_argument("--core-tests", default = "")
    ap.add_argument("--zoo-tests", default = "")
    ap.add_argument("--pytest-t211", action = "store_true")
    ap.add_argument("--no-t213", action = "store_true")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    checkout = str(Path(args.checkout).resolve())
    obs: dict = {"state": args.state, "checkout": checkout}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = checkout, capture_output = True,
                                     text = True).stdout.strip()
    obs["git_diff_shortstat"] = subprocess.run(["git", "diff", "--shortstat"], cwd = checkout, capture_output = True,
                                               text = True).stdout.strip()
    zoo = out_dir / f"zoo_{args.state}"
    zlog = out_dir / f"zoo_setup_{args.state}.log"
    if not (zoo / ".git").exists():
        obs["zoo_clone"] = [sh(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", args.zoo_repo, str(zoo)], zlog),
                            sh(["git", "-c", "core.autocrlf=false", "checkout", "-q", "--detach", args.zoo_sha], zlog,
                               cwd = str(zoo))]
    if args.state == "head" and args.zoo_head_patch:
        obs["zoo_patch"] = sh(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=nowarn",
                               str(HERE / args.zoo_head_patch)], zlog, cwd = str(zoo))
    obs["zoo_dir"] = str(zoo)
    obs["zoo_diff_shortstat"] = subprocess.run(["git", "diff", "--shortstat"], cwd = zoo, capture_output = True,
                                               text = True).stdout.strip()
    obs["zoo_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True,
                                     text = True).stdout.strip()
    dump()
    names = [c for c in (args.cells.split(",") if args.cells else CELLS) if c]
    obs["unknown_cells"] = [c for c in names if c not in CELLS]
    names = [c for c in names if c in CELLS and args.state in CELLS[c][3]]
    pythons = {"t211": args.python}
    if not args.no_t213 and (any(CELLS[c][0] == "t213" for c in names) or args.core_tests or args.zoo_tests):
        pythons["t213"] = build_t213(out_dir, args.python, args.t213_spec, args.t213_index, obs)
        dump()
    env = make_env(checkout, str(zoo), {})
    obs["cells"] = {}
    for name in names:
        py = pythons.get(CELLS[name][0])
        if not py:
            obs["cells"][name] = {"error": f"no python for track {CELLS[name][0]}", "stage": "setup"}
            continue
        obs["cells"][name] = run_cell(name, py, env, out_dir, args.state)
        dump()
    tracks = [t for t in (["t213"] + (["t211"] if args.pytest_t211 else [])) if pythons.get(t)]
    for track in tracks:
        penv = dict(env)
        penv["UNSLOTH_COMPILE_LOCATION"] = str(out_dir / f"compiled_{args.state}_pytest_{track}")
        if args.core_tests:
            obs[f"pytest_core_{track}"] = run_pytest(checkout, [t for t in args.core_tests.split(",") if t],
                                                     f"core_{track}", penv, out_dir, args.state, pythons[track], 2400)
            dump()
        if args.zoo_tests:
            zenv = dict(penv)
            zenv["PYTHONPATH"] = str(zoo) + os.pathsep + penv["PYTHONPATH"]
            obs[f"pytest_zoo_{track}"] = run_pytest(str(zoo), [t for t in args.zoo_tests.split(",") if t],
                                                    f"zoo_{track}", zenv, out_dir, args.state, pythons[track], 2400)
            dump()
    dump()
    if args.state == "head":
        # Keep the uploaded artifact small: the random MoE checkpoint and the torch venv are GBs.
        import shutil
        for d in ("moe_ckpt", "venv_t213"):
            shutil.rmtree(out_dir / d, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
