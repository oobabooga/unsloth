#!/usr/bin/env python3
"""Interleaved A/B/C probe for the ROCm combo-kernel steady-step question (unsloth-zoo #3681 follow-up). Observes only.

At the head state (main + candidate fix) it runs three zoo trees alternately, every run a fresh process with its own
empty TORCHINDUCTOR_CACHE_DIR, TRITON_CACHE_DIR, UNSLOTH_COMPILE_LOCATION and UNSLOTH_MEGA_CACHE_DIR (cold compile):
  bench  copy of the base tree (main) with benchmark_combo_kernel forced True: the pre-#3681 behaviour (the #3681
         dynamic-reduction refusal only acts with the benchmark off, so it is inert here)
  main   copy of the base tree (main, #3681 merged)
  fix    the head checkout (main + fix)
Order per round rotates (bench main fix / fix main bench / main fix bench / bench fix main ...) so drift averages out.
The copies live outside both checkouts and their cells run without the import-audit hook (deliberately foreign
trees); each cell records unsloth_zoo.__file__, which the criteria check per arm. The base state runs nothing heavy."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDERS = [("bench", "main", "fix"), ("fix", "main", "bench"), ("main", "fix", "bench"), ("bench", "fix", "main"),
          ("main", "bench", "fix"), ("fix", "bench", "main")]
BENCH_LINE = re.compile(r'("benchmark_combo_kernel"\s*:\s*)getattr\(torch\.version, "hip", None\) is None,')
ERR_RE = re.compile(r"(InductorError|BackendCompilerFailed|LoweringException|torch\._dynamo\.exc\.|"
                    r"Dynamic shape on reduction dimension|CompilationError|Unsupported:|recompil|"
                    r"graph break|Traceback \(most recent call last\))", re.I)


def _env(tree: str, cache: Path, audited: bool) -> dict:
    env = dict(os.environ)
    pp = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p]
    if not audited:
        site = env.get("AMD_CI_AUDIT_SITE")
        pp = [p for p in pp if not (site and os.path.normcase(p) == os.path.normcase(site))]
        for k in ("AMD_CI_AUDIT_DIR", "AMD_CI_AUDIT_SITE", "AMD_CI_AUDIT_PACKAGES"):
            env.pop(k, None)
    env["PYTHONPATH"] = os.pathsep.join([tree] + pp)
    env["UNSLOTH_IS_PRESENT"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "inductor")
    env["TRITON_CACHE_DIR"] = str(cache / "triton")
    env["UNSLOTH_COMPILE_LOCATION"] = str(cache / "unsloth_compiled_cache")
    env["UNSLOTH_MEGA_CACHE_DIR"] = str(cache / "mega_cache")
    for k in ("UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "UNSLOTH_COMBO_KERNELS", "UNSLOTH_MEGA_CACHE"):
        env.pop(k, None)
    return env


def run_cell(python, tree, audited, case, tag, out_dir: Path, work: Path, steps, timeout) -> dict:
    out, log = out_dir / f"cell_{tag}.json", out_dir / f"cell_{tag}.log"
    cache = work / tag
    shutil.rmtree(cache, ignore_errors = True)
    cache.mkdir(parents = True)
    cmd = [python, str(HERE / "am25_cell.py"), "--case", case, "--out", str(out), "--steps", str(steps)]
    t = time.time()
    with open(log, "wb") as fh:
        try:
            rc = subprocess.run(cmd, cwd = str(cache), env = _env(tree, cache, audited), stdout = fh,
                                stderr = subprocess.STDOUT, timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec: dict = {"rc": rc, "wall": round(time.time() - t, 1), "tree": tree, "audited": audited}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["parse_error"] = repr(e)
    else:
        rec["missing_output"] = True
    text = log.read_text(encoding = "utf-8", errors = "replace")
    hits = [ln.strip()[:300] for ln in text.splitlines() if ERR_RE.search(ln)]
    rec["err_lines_n"] = len(hits)
    rec["err_lines"] = hits[:40]
    rec["log_tail"] = text[-3000:]
    shutil.rmtree(cache, ignore_errors = True)
    return rec


def _states_paths(checkout: str) -> dict:
    work = os.environ.get("AMD_CI_WORK") or os.environ.get("AMD_CI_BOOTSTRAP") or ""
    cands = sorted(Path(work).glob("out/**/states.json")) if work else []
    norm = lambda p: os.path.normcase(os.path.realpath(str(p)))  # noqa: E731
    for f in cands:
        try:
            paths = json.loads(f.read_text(encoding = "utf-8")).get("paths") or {}
        except Exception:  # noqa: BLE001
            continue
        if paths.get("head") and norm(paths["head"]) == norm(checkout):
            return {"file": str(f), **paths}
    sib = Path(checkout).parent / "base"
    if Path(checkout).name == "head" and (sib / "unsloth_zoo").is_dir():
        return {"file": None, "base": str(sib), "head": checkout, "via": "sibling of the head checkout"}
    return {"file": None, "searched": [str(c) for c in cands]}


def make_tree(src: str, dst: Path, force_bench: bool) -> dict:
    shutil.rmtree(dst, ignore_errors = True)
    shutil.copytree(Path(src) / "unsloth_zoo", dst / "unsloth_zoo",
                    ignore = shutil.ignore_patterns("__pycache__", "*.pyc"))
    info = {"src": src, "dst": str(dst)}
    if force_bench:
        p = dst / "unsloth_zoo" / "temporary_patches" / "common.py"
        s = p.read_text(encoding = "utf-8")
        s2, n = BENCH_LINE.subn(r"\1True,", s)
        p.write_text(s2, encoding = "utf-8")
        info["bench_forced_subs"] = n
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--case", default = "full_sft")
    ap.add_argument("--rounds", type = int, default = 4)
    ap.add_argument("--steps", type = int, default = 60)
    ap.add_argument("--timeout", type = int, default = 1800)
    ap.add_argument("--arms", default = "bench,main,fix")
    ap.add_argument("--ensure-triton-windows", default = "")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent
    root = Path(os.environ.get("RUNNER_TEMP") or out_dir) / "am25"
    obs: dict = {"state": args.state, "checkout": args.checkout, "runs": {}}
    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout,
                                     capture_output = True, text = True).stdout.strip()
    if args.state != "head":
        obs["role"] = "base state: no runs (the head state runs all arms interleaved)"
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0
    if args.ensure_triton_windows and os.name == "nt":
        chk = [args.python, "-c", "import triton; print(triton.__version__)"]
        r = subprocess.run(chk, capture_output = True, text = True)
        rec = {"before": (r.stdout.strip() or r.stderr.strip()[-200:])}
        if r.returncode != 0:
            ins = subprocess.run([args.python, "-m", "pip", "install", "-q", args.ensure_triton_windows],
                                 capture_output = True, text = True, timeout = 900)
            rec["install_rc"], rec["install_tail"] = ins.returncode, (ins.stdout + ins.stderr)[-1500:]
            r = subprocess.run(chk, capture_output = True, text = True)
        rec["after"] = r.stdout.strip() or r.stderr.strip()[-300:]
        obs["triton_windows"] = rec
    paths = _states_paths(args.checkout)
    obs["states_paths"] = paths
    base = paths.get("base")
    if not base:
        obs["error"] = "could not find the base checkout in states.json"
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0
    obs["base_git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = base,
                                          capture_output = True, text = True).stdout.strip()
    trees = {"fix": (args.checkout, True)}
    obs["trees"] = {"fix": {"src": args.checkout}}
    obs["trees"]["main"] = make_tree(base, root / "tree_main", False)
    obs["trees"]["bench"] = make_tree(base, root / "tree_bench", True)
    trees["main"] = (obs["trees"]["main"]["dst"], False)
    trees["bench"] = (obs["trees"]["bench"]["dst"], False)
    arms = args.arms.split(",")
    obs["order"] = []
    for i in range(args.rounds):
        for arm in [a for a in ORDERS[i % len(ORDERS)] if a in arms]:
            tag = f"{arm}_r{i}"
            obs["order"].append(tag)
            tree, audited = trees[arm]
            obs["runs"].setdefault(arm, []).append(
                run_cell(args.python, tree, audited, args.case, tag, out_dir, root / "runs", args.steps, args.timeout))
            args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
