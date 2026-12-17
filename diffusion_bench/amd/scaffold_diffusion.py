#!/usr/bin/env python3
"""Build a ready-to-push AMD CI branch that runs diffusion_bench on gfx1151, through amd_ci/scaffold.py.

  python diffusion_bench/amd/scaffold_diffusion.py --pr 11766 --out $WORKSPACE/temp/dbench_amd/ci_dbench_pr11766
  python diffusion_bench/amd/scaffold_diffusion.py --pr 11766 --windows --out .../ci_dbench_pr11766w
  python diffusion_bench/amd/scaffold_diffusion.py --pr 11713 --mode differential \\
      --defect slow:heavy_q21_fbcache:heavy_q21_bf16:0.9 --only 'heavy_q21_*' --out .../ci_dbench_pr11713

What it adds on top of amd_ci/scaffold.py (which it calls, so the toolkit, the templates and the lint stay the
single source of truth):
  - probe diffusion_bench/amd/diffusion_probe.py and criteria amd/criteria_no_regression.py (default) or
    amd/criteria_differential.py, with the probe args after "--" so differential.py passes them through;
  - Linux: --no-suites (the GPU job is the whole point), and the GPU job's timeout raised to 330 min (installs
    plus base and head cells; the probe's --budget-min keeps each state inside it);
  - Windows: the template's commented-out concurrency group enabled as amd-ci-gfx1151-gpu-windows (every past
    Windows GPU measurement used it) and the job timeout raised the same way; the probe installs ROCm torch
    from repo.amd.com/rocm/whl/gfx1151 into the job's venv itself (--install auto);
  - a copy of diffusion_bench/ next to amd_ci/, because the runner checks out this branch and nothing else;
  - the lint again on the edited workflow, and the push command printed, never run.

Plan route (plan.py output; one amd VM = one branch):
  python diffusion_bench/amd/scaffold_diffusion.py --plan PLAN.json --vm amd-gfx1151-linux-1 --out DIR \
      [--base-sha SHA] [--bline-ref TAG]          # defaults: the plan's revisions
  Linux: amd/gen_workflow.py jobs, base = unsloth at the plan's SHA, head = base + a no-op marker re-running one
  Studio cell (an extra A/A point). Windows needs an anchor PR for amd_ci's states (--pr N [--merged]) and runs the
  plan's cells through the --pr route.
  Linux split (default, --max-job-min 45): the exclusive gfx1151 lane is ONE card shared by every workspace, and a
  whole VM in one job held it for 2-4 h (2026-12-08 C4 sweep, mostly the model fetch inside the job). The VM's
  cells are packed into PARTS, each its own branch and push_queue ticket (so the queue's round robin serves other
  owners between parts), each estimated at most --max-job-min: --setup-min + the fetch of the part's model
  families (comparison disk_gib x --fetch-min-per-gib) + its trial + its cells + the head's re-runs. A comparison
  (every arm, A/A repeat, parity probe and reference of one family x budget) is never split: its arms stay in one
  job on one runner; one larger than the bound gets a part of its own. The runners keep no cache between jobs, so
  a model family whose download is estimated over --max-refetch-min (10) is never split over parts either (it
  would download twice); a comparison with no disk_gib counts --unknown-fetch-min (20) and so stays whole. Each part runs ONE job: its own trial first
  (the per-job warm-up and stop rule; base and head), then its comparisons. Comparisons with no timed cell (a
  quality / parity VM) go to one shared-GPU part (no exclusive group). Cell estimates: --measured (a JSON
  {tag: minutes} or run dirs of record.json) over the plan's est_min, else --default-cell-min. Part 1 keeps --out
  and --branch; part k is OUT-p<k> / BRANCH-p<k>, the shared part OUT-shared / BRANCH-shared; parts.json in --out
  lists them. --max-job-min 0: the old single branch (t0_trial then m1_cells).
Both routes get gen_workflow's harness invariants (AOTriton opt-in asserted, CI unset, Windows profiler off, a
step timeout and a kill step for arms that never exit).

It never pushes, never writes a secret into the workflow, and refuses an --out that already holds workflows.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLKIT = HERE.parent
sys.path.insert(0, str(TOOLKIT))
sys.path.insert(0, str(HERE))

import gen_workflow as GW  # noqa: E402
import public_bundle as PB  # noqa: E402 - the pushed toolkit is the rewritten public copy
AMD_CI = TOOLKIT.parent / "amd_ci"
HOST_REPO = "https://github.com/oobabooga/unsloth.git"

DEFAULT_MAX_JOB_MIN = 45.0
DEFAULT_SETUP_MIN = 15.0          # observed 5-10 min before the fetch (install, flash-attention, baseline venvs)
DEFAULT_FETCH_MIN_PER_GIB = 1.0   # ~17 MB/s: the 12-08 fetch steps took 20-132 min
DEFAULT_CELL_MIN = 10.0           # conservative: a gfx1151 first image is ~5x a warm one
DEFAULT_MAX_REFETCH_MIN = 10.0    # a family downloading longer than this is never split over parts
DEFAULT_UNKNOWN_FETCH_MIN = 20.0  # a comparison with no disk_gib: assume a real download (kept whole)

WIN_CONCURRENCY_OFF = ("    # concurrency:\n"
                       "    #   group: amd-ci-gfx1151-gpu-windows\n"
                       "    #   cancel-in-progress: false\n")
WIN_CONCURRENCY_ON = ("    concurrency:\n"
                      "      group: amd-ci-gfx1151-gpu-windows\n"
                      "      cancel-in-progress: false\n")


def quote_for(windows: bool, arg: str) -> str:
    # Single quotes are literal in both bash and PowerShell 5.1, which keeps fnmatch patterns from globbing.
    if any(ch in arg for ch in "*?[] '\"$;&|<>(){}"):
        return "'" + arg.replace("'", "''" if windows else "'\"'\"'") + "'"
    return arg


def _state_patterns(tokens: list) -> tuple:
    """(--only patterns, {state: [--state-only patterns]}) from probe argv tokens (both `--x v` and `--x=v`)."""
    only, per = [], {}
    it = iter(range(len(tokens)))
    for i in it:
        t = tokens[i]
        for flag in ("--only", "--state-only"):
            if t == flag and i + 1 < len(tokens):
                v = tokens[i + 1]
                next(it, None)
            elif t.startswith(flag + "="):
                v = t[len(flag) + 1:]
            else:
                continue
            if flag == "--only":
                only.append(v)
            else:
                k, _, pat = v.partition("=")
                if k and pat:
                    per.setdefault(k, []).append(pat)
            break
    return only, per


def state_only_problem(tokens: list, cells: list, mode: str) -> str | None:
    """Why a regression run with these probe args can only end INCONCLUSIVE, or None.
    criteria_common's "--state-only" gate needs the head's cells to be a subset of the base's: base-only narrowing
    (`--state-only 'base=trial__*'` with the cells under test in --only) runs them at head alone, so every such run
    burns its exclusive slot and fails by construction (2026-12-08/09: 19 of 28 Windows diffusion failures). With
    the spec's cells known this compares the selections; without them, the patterns."""
    if mode != "regression":
        return None
    only, per = _state_patterns(tokens)
    if "base" not in per:
        return None
    base_p, head_p = per["base"], per.get("head") or only
    if not head_p:
        from diffusion_probe import DEFAULT_ONLY  # noqa: PLC0415 - the probe's own default selection

        head_p = list(DEFAULT_ONLY)
    tags = [c.get("tag") for c in cells or [] if c.get("tag") and not c.get("skip")]
    if tags:
        def sel(pats: list) -> set:
            return {t for t in tags if not pats or any(fnmatch.fnmatch(t, p) for p in pats)}

        extra = sorted(sel(head_p) - sel(base_p))
    else:
        extra = sorted(p for p in head_p if not any(fnmatch.fnmatch(p, b) for b in base_p))
    if not extra:
        return None
    return (f"--state-only base={base_p} narrows the base below the head: {len(extra)} head cell(s) never run at "
            f"base ({extra[:4]}{' ...' if len(extra) > 4 else ''}). criteria_no_regression needs head cells to be a "
            f"subset of base cells, so this run can only end INCONCLUSIVE. Drop the base-only --state-only (run the "
            f"same cells at both states), narrow the HEAD instead (--state-only head=...), or use --mode "
            f"differential with a --defect the base must show.")


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr", type = int, default = None, help = "required except for --plan on Linux")
    ap.add_argument("--plan", type = Path, default = None, help = "plan.py output (with --vm)")
    ap.add_argument("--vm", default = None, help = "the plan's amd VM id")
    ap.add_argument("--base-sha", default = None, help = "--plan Linux: unsloth commit (default: plan revisions)")
    ap.add_argument("--bline-ref", default = None,
                    help = "--plan: BlineUI tag / sha (default: plan revisions); Windows: the probe's --baseline-ref")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--branch", default = None, help = "default amd-ci-dbench-pr<N>[-win]")
    ap.add_argument("--merged", action = "store_true", help = "PR already merged: merge commit vs its parent")
    ap.add_argument("--windows", action = "store_true")
    ap.add_argument("--mode", choices = ["regression", "differential"], default = "regression")
    ap.add_argument("--defect", default = None, help = "differential only, e.g. broken:zimg_fp8")
    ap.add_argument("--spec", default = "diffusion_bench/specs/amd_strix_small.json",
                    help = "path inside the branch")
    ap.add_argument("--only", action = "append", default = [], help = "cell patterns (default: the probe's)")
    ap.add_argument("--budget-min", type = float, default = 100.0, help = "per state")
    ap.add_argument("--edge", default = None, help = "edge-suite command for the probe to record (TODO(verify))")
    ap.add_argument("--probe-extra", default = "", help = "more probe args, appended verbatim")
    ap.add_argument("--job-timeout-min", type = int, default = 330)
    ap.add_argument("--cell-timeout", type = float, default = 3600.0, help = "--plan: per cell, seconds (kills the arm)")
    ap.add_argument("--patch", default = None, help = "amd_ci/scaffold.py --patch (head = --patch-base + this diff)")
    ap.add_argument("--patch-base", default = None)
    ap.add_argument("--max-job-min", type = float, default = DEFAULT_MAX_JOB_MIN,
                    help = "--plan Linux: split the VM into exclusive jobs (own branches) of about this many minutes "
                           "each; 0 = one branch, no split")
    ap.add_argument("--setup-min", type = float, default = DEFAULT_SETUP_MIN,
                    help = "--plan Linux split: per-job setup inside the exclusive hold (install, venvs, preflight)")
    ap.add_argument("--fetch-min-per-gib", type = float, default = DEFAULT_FETCH_MIN_PER_GIB,
                    help = "--plan Linux split: model download minutes per GiB of a family (comparison disk_gib)")
    ap.add_argument("--default-cell-min", type = float, default = DEFAULT_CELL_MIN,
                    help = "--plan Linux split: a cell with no estimate and no measurement")
    ap.add_argument("--max-refetch-min", type = float, default = DEFAULT_MAX_REFETCH_MIN,
                    help = "--plan Linux split: a model family whose download is estimated over this stays in one "
                           "part (the runners keep no cache: a split family downloads twice)")
    ap.add_argument("--unknown-fetch-min", type = float, default = DEFAULT_UNKNOWN_FETCH_MIN,
                    help = "--plan Linux split: download estimate for a comparison with no disk_gib in the plan")
    ap.add_argument("--measured", action = "append", type = Path, default = [],
                    help = "--plan Linux split: measured cell minutes, a JSON {tag: minutes} or a run dir of "
                           "record.json files (repeatable; overrides the plan's est_min)")
    args = ap.parse_args()

    plan_spec_rel = None
    baseline_ref = args.bline_ref
    if args.plan:
        if not args.vm:
            ap.error("--plan needs --vm")
        plan = json.loads(args.plan.read_text(encoding = "utf-8"))
        vm = next((v for v in plan["vms"] if v["vm_id"] == args.vm), None)
        if vm is None or not vm["target"].startswith("amd:"):
            ap.error(f"--vm {args.vm!r} is not an amd VM of the plan")
        if vm["target"].endswith("windows") != args.windows:
            ap.error(f"{args.vm} is {vm['target']}: pass --windows exactly when the target is Windows")
        if not args.windows:
            return plan_linux(args, plan, vm)
        if args.pr is None:
            ap.error("--plan on Windows needs an anchor --pr N (amd_ci states); add --merged for a merged PR")
        # the Windows route has no baseline step: the probe checks the baseline out at this ref and builds its venv
        baseline_ref = baseline_ref or (plan.get("revisions") or {}).get("bline_ref")
        plan_spec_rel = f"diffusion_bench/specs/plan_{args.vm}.json"
        args.spec = plan_spec_rel
        if not args.only:
            # the probe's default selection is the small spec's prefixes (tiny_* sdxlt_* zimg_* wan_*), which match
            # no plan tag: name the VM's cells, trial first, or the run measures nothing (val_nov21 Windows trial:
            # "no cells of plan_amd-gfx1151-windows-1.json match", INCONCLUSIVE)
            import matrix  # noqa: PLC0415

            tags = [c["tag"] for c in matrix.plan_spec(args.plan, args.vm)["cells"]]
            args.only = [t for t in tags if t.startswith("trial__")] + [t for t in tags if not t.startswith("trial__")]
    elif args.pr is None:
        ap.error("--pr is required (or --plan --vm)")

    if args.mode == "differential" and not args.defect:
        ap.error("--mode differential needs --defect (the VOID rule needs to know what the base must show)")
    if args.mode == "regression" and args.defect:
        ap.error("--defect only means something with --mode differential")
    branch = args.branch or f"amd-ci-dbench-pr{args.pr}" + ("-win" if args.windows else "")
    criteria = f"diffusion_bench/amd/criteria_{'differential' if args.mode == 'differential' else 'no_regression'}.py"
    probe_args = ["--spec", args.spec, "--budget-min", str(args.budget_min)]
    for pat in args.only:
        probe_args += ["--only", pat]
    if args.defect:
        probe_args += ["--defect", args.defect]
    if args.edge:
        probe_args += ["--edge", args.edge]
    if args.windows and baseline_ref:
        probe_args += ["--baseline-ref", baseline_ref]
    probe_str = "-- " + " ".join(quote_for(args.windows, a) for a in probe_args)
    if args.probe_extra:
        probe_str += " " + args.probe_extra
    try:
        extra_tokens = shlex.split(args.probe_extra or "")
    except ValueError as e:
        ap.error(f"--probe-extra does not parse: {e}")
    kit_cells = spec_cells(args.spec)
    if plan_spec_rel and not kit_cells:
        import matrix  # noqa: PLC0415

        kit_cells = matrix.plan_spec(args.plan, args.vm)["cells"]
    bad = state_only_problem(probe_args + extra_tokens, kit_cells, args.mode)
    if bad:
        raise SystemExit(f"refusing: {bad}")

    cmd = [sys.executable, str(AMD_CI / "scaffold.py"), "--pr", str(args.pr), "--out", str(args.out),
           "--branch", branch, "--probe", "diffusion_bench/amd/diffusion_probe.py", "--criteria", criteria,
           "--probe-args", probe_str]
    if args.merged:
        cmd.append("--merged")
    if args.patch:
        cmd += ["--patch", args.patch, "--patch-base", args.patch_base or ""]
    cmd.append("--windows" if args.windows else "--no-suites")
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush = True)
    # The check above compared the plan's real cells; scaffold.py's own pattern-only check would be redundant.
    rc = subprocess.run(cmd, capture_output = True, text = True,
                        env = {**os.environ, "AMD_CI_STATE_ONLY_CHECKED": "1"})
    if rc.returncode != 0:
        print(rc.stdout + rc.stderr)
        print("amd_ci/scaffold.py failed; nothing else done")
        return rc.returncode

    wf = args.out / ".github" / "workflows" / f"{branch}.yml"
    text = wf.read_text(encoding = "utf-8")
    if args.windows:
        if WIN_CONCURRENCY_OFF not in text:
            raise SystemExit("the Windows template's commented concurrency block moved; update scaffold_diffusion.py")
        text = text.replace(WIN_CONCURRENCY_OFF, WIN_CONCURRENCY_ON, 1)
    text = (GW.harden_windows(text, args.job_timeout_min - 30) if args.windows
            else GW.harden_linux_template(text, args.job_timeout_min - 30))
    if "    timeout-minutes: 120\n" not in text:
        raise SystemExit("the GPU job's 'timeout-minutes: 120' moved; update scaffold_diffusion.py")
    text = text.replace("    timeout-minutes: 120\n", f"    timeout-minutes: {args.job_timeout_min}\n")
    text = text.replace(f'name: "AMD CI{" (Windows)" if args.windows else ""}: validate PR {args.pr}"',
                        f'name: "AMD CI{" (Windows)" if args.windows else ""}: diffusion_bench PR {args.pr} '
                        f'({args.mode})"', 1)
    text = GW.with_baseline_repo(PB.rewrite_text(text))  # paths / spec names as in the public copy
    bad = GW.public_problems(text)  # the branch is pushed to a public fork: no baseline-UI name in the workflow
    if bad:
        raise SystemExit(f"the generated workflow names the baseline UI (public fork): {bad[:5]}")
    wf.write_text(text, encoding = "utf-8")

    PB.write(args.out / "diffusion_bench", TOOLKIT)  # the rewritten public copy (public_bundle.py)
    from targets import common as TC  # noqa: PLC0415

    if plan_spec_rel:
        import matrix  # noqa: PLC0415

        pspec = matrix.plan_spec(args.plan, args.vm)
        spec_path = args.out / PB.rewrite_text(plan_spec_rel)
        spec_path.write_text(PB.rewrite_text(json.dumps(pspec, indent = 1)), encoding = "utf-8")
        TC.write_public_kit(args.out / "diffusion_bench", pspec["cells"])
    elif kit_cells:
        TC.write_public_kit(args.out / "diffusion_bench", kit_cells)
    else:
        # The spec could not be read here, so whether a cell runs Studio over HTTP is unknown: ship the kit (small)
        # rather than a branch whose cells die on "studio_test_kit not found" (2026-12-09 gfxwin runs, base 0/2).
        print(f"note: --spec {args.spec} not readable at scaffold time; shipping studio_test_kit in case")
        TC.write_public_kit(args.out / "diffusion_bench", [{"backend": "studio_http"}])
    leak = PB.problems(args.out)
    if leak:
        raise SystemExit(f"{args.out} would name the baseline UI on a public push: {leak[:10]}")
    lint = subprocess.run([sys.executable, str(AMD_CI / "lib" / "lint_workflow.py"), str(wf)],
                          capture_output = True, text = True)
    print(lint.stdout + lint.stderr)
    if lint.returncode != 0:
        print("lint found error-level problems after the diffusion edits; fix them before pushing")
        return lint.returncode
    print(f"""wrote {wf}
branch contents: .github/workflows/{branch}.yml, amd_ci/, diffusion_bench/ (no other workflow can fire)
mode {args.mode}{' defect ' + args.defect if args.defect else ''}; probe args: {probe_str}

next (NOT run by this script; the push TRIGGERS the run):
  cd {args.out} && git init -q && git checkout -q -b {branch}
  git add -A && git commit -q -m "diffusion_bench PR {args.pr} on gfx1151 ({'Windows' if args.windows else 'Linux'})"
  git remote add ooba {HOST_REPO}
  git push -q ooba HEAD:refs/heads/{branch}

monitor and read the verdict (not the tick):
  RUN=$(gh run list --repo oobabooga/unsloth --branch {branch} --limit 1 --json databaseId --jq '.[0].databaseId')
  gh run download $RUN --repo oobabooga/unsloth -D $WORKSPACE/temp/dbench_amd/run_$RUN
  find $WORKSPACE/temp/dbench_amd/run_$RUN -name VERDICT.md -exec cat {{}} +
""")
    return 0


def spec_cells(spec: str | None) -> list:
    """The cells of a --spec (a path, or a name under diffusion_bench/specs/); [] when it cannot be read."""
    # TOOLKIT.parent / spec: the default and the plan route name it as the branch does ("diffusion_bench/specs/
    # x.json"), which only resolved from scripts/ as cwd; elsewhere it read as no cells and shipped no kit.
    for cand in ((Path(spec), TOOLKIT.parent / spec, TOOLKIT / spec, TOOLKIT / "specs" / f"{spec}.json",
                  TOOLKIT / "specs" / spec) if spec else ()):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding = "utf-8")).get("cells") or []
            except ValueError:
                return []
    return []


def plan_linux(args, plan: dict, vm: dict) -> int:
    """--plan on Linux: gen_workflow jobs over the VM's cells (trial first), the toolkit + amd_ci copied in."""
    import matrix  # noqa: PLC0415

    rev = plan.get("revisions") or {}
    base_sha = args.base_sha or rev.get("unsloth_sha")
    bline_ref = args.bline_ref or rev.get("bline_ref")
    if not base_sha or not bline_ref:
        raise SystemExit("--plan: no unsloth_sha / bline_ref in the plan's revisions; pass --base-sha / --bline-ref")
    if (args.out / ".github" / "workflows").exists() and any((args.out / ".github" / "workflows").glob("*.yml")):
        raise SystemExit(f"{args.out} already holds workflows; pick a fresh --out")
    branch = args.branch or f"amd-ci-dbench-{args.vm}"
    spec_rel = f"diffusion_bench/specs/plan_{args.vm}.json"
    spec = matrix.plan_spec(args.plan, args.vm)
    if (getattr(args, "max_job_min", 0) or 0) > 0:
        return plan_linux_split(args, plan, vm, spec, spec_rel, branch, base_sha, bline_ref)
    tags = [c["tag"] for c in spec["cells"]]
    trial = [t for t in tags if t.startswith("trial__")]
    rest = [t for t in tags if not t.startswith("trial__")]
    ref = next((c["tag"] for c in spec["cells"] if c["backend"] == "studio" and not c["tag"].startswith("trial__")),
               rest[0] if rest else None)
    budget = max(60.0, float(vm.get("est_min") or 0) * 1.3)
    jobs = []
    if trial:
        jobs.append({"id": "t0_trial", "title": f"Trial ({trial[0]})", "spec": spec_rel, "only": trial,
                     "head_only": trial, "criteria": "no_regression", "preflight_gib": 20, "budget_min": 60,
                     "cell_timeout": 2400, "trial": True})
    jobs.append({"id": "m1_cells", "title": f"{vm['target']} {len(rest)} cells", "spec": spec_rel, "only": rest,
                 "head_only": [ref] if ref else [], "criteria": "no_regression", "preflight_gib": 50,
                 "budget_min": budget, "cell_timeout": args.cell_timeout})
    wf, rc = emit_plan_branch(args.out, branch, plan.get("name", "plan"), jobs, spec, spec_rel, vm, base_sha,
                              bline_ref)
    if rc:
        return rc
    print(f"""wrote {wf}
jobs: {[j['id'] for j in jobs]}; base unsloth {base_sha[:12]}, baseline UI {bline_ref}; {len(rest)} cells + trial

next (NOT run by this script; the push TRIGGERS the run):
  cd {args.out} && git init -q && git checkout -q -b {branch}
  git add -A && git commit -q -m "diffusion_bench {args.vm} on gfx1151 (Linux)"
  git remote add ooba {HOST_REPO}
  git push -q ooba HEAD:refs/heads/{branch}
""")
    return 0


def emit_plan_branch(out: Path, branch: str, title: str, jobs: list, spec: dict, spec_rel: str, vm: dict,
                     base_sha: str, bline_ref: str, extra_meta: dict | None = None) -> tuple:
    """One plan-route branch dir: workflow, public toolkit copy, spec, amd_ci libs, lint, plan_vm.json.
    Returns (workflow path, lint rc)."""
    if (out / ".github" / "workflows").exists() and any((out / ".github" / "workflows").glob("*.yml")):
        raise SystemExit(f"{out} already holds workflows; pick a fresh --out")
    text = GW.render_linux({"branch": branch, "title": title, "jobs": jobs}, base_sha, bline_ref)
    wf = GW.write(out, branch, PB.rewrite_text(text))
    PB.write(out / "diffusion_bench", TOOLKIT)  # the rewritten public copy (public_bundle.py)
    from targets import common as TC  # noqa: PLC0415

    TC.write_public_kit(out / "diffusion_bench", spec["cells"])  # Studio-over-HTTP launcher, when used
    (out / spec_rel).write_text(PB.rewrite_text(json.dumps(spec, indent = 1)), encoding = "utf-8")
    for sub in ("lib", "criteria", "probes"):
        shutil.copytree(AMD_CI / sub, out / "amd_ci" / sub, dirs_exist_ok = True,
                        ignore = shutil.ignore_patterns("__pycache__", "*.pyc"))
    lint = subprocess.run([sys.executable, str(AMD_CI / "lib" / "lint_workflow.py"), str(wf)],
                          capture_output = True, text = True)
    print(lint.stdout + lint.stderr)
    if lint.returncode != 0:
        print("lint found error-level problems in the generated workflow; fix gen_workflow.py before pushing")
        return wf, lint.returncode
    (out / "plan_vm.json").write_text(PB.rewrite_text(json.dumps({"vm": vm, "base_sha": base_sha,
                                                                   "bline_ref": bline_ref, "branch": branch,
                                                                   **(extra_meta or {})},
                                                                  indent = 1)), encoding = "utf-8")
    leak = PB.problems(out)
    if leak:
        raise SystemExit(f"{out} would name the baseline UI on a public push: {leak[:10]}")
    return wf, 0


# ---------------------------------------------------------------------------------------------- the split (pure)
def load_measured(paths: list) -> dict:
    """{tag: minutes} from JSON maps and / or run dirs of record.json (load_s + every render's wall_s; the
    slowest state / repeat wins: an estimate that is too low is what makes a hold long)."""
    out: dict = {}
    for p in paths or []:
        p = Path(p)
        if p.is_file():
            for k, v in (json.loads(p.read_text(encoding = "utf-8")) or {}).items():
                out[k] = max(out.get(k, 0.0), float(v))
            continue
        for rec_path in sorted(p.rglob("record.json")) if p.is_dir() else []:
            try:
                rec = json.loads(rec_path.read_text(encoding = "utf-8"))
            except (OSError, ValueError):
                continue
            tag = rec.get("tag")
            secs = float(rec.get("load_s") or 0) + sum(float(r.get("wall_s") or 0) for r in rec.get("renders") or [])
            if tag and secs > 0:
                out[tag] = max(out.get(tag, 0.0), secs / 60.0)
    return out


def cell_minutes(item: dict, measured: dict, default_min: float) -> float:
    if item["tag"] in measured:
        return float(measured[item["tag"]])
    est = float(item.get("est_min") or 0)
    return est if est > 0 else float(default_min)


def group_items(items: list) -> tuple:
    """(trial items, groups in plan order). A group = every item of one comparison (arms, A/A repeats, parity
    probes, references): the unit that is never split. An item with no comparison is a group of its own."""
    trials = [it for it in items if it.get("trial") or str(it["tag"]).startswith("trial__")]
    groups: dict = {}
    for it in items:
        if it in trials:
            continue
        key = it.get("comparison") or f"solo:{it['tag']}"
        groups.setdefault(key, []).append(it)
    return trials, [{"key": k, "items": v, "timed": any(i.get("timed") for i in v),
                     "family": v[0].get("family")} for k, v in groups.items()]


def part_minutes(groups: list, cmin, fetch_of, setup_min: float) -> float:
    """The exclusive hold of one job: setup + one fetch per family + trial (base and head) + every cell (base) +
    the head's A/A re-run of the first cell."""
    if not groups:
        return 0.0
    first = cmin(groups[0]["items"][0])
    trial = 0.5 * first
    fams: dict = {}
    for g in groups:
        fams[g["family"] or g["key"]] = max(fams.get(g["family"] or g["key"], 0.0), fetch_of(g))
    cells = sum(cmin(it) for g in groups for it in g["items"])
    return setup_min + sum(fams.values()) + 2 * trial + cells + first


def split_parts(items: list, max_min: float, cmin, fetch_of = lambda g: 0.0, setup_min: float = 0.0,
                max_refetch_min: float = DEFAULT_MAX_REFETCH_MIN) -> list:
    """Pack a VM's slot items into parts. Timed groups -> exclusive parts of at most max_min (estimated; a unit
    over it gets a part alone, flagged "over"); untimed groups -> one shared part. Each part: {"mode", "groups",
    "est_min", "over"}.

    The runners keep no cache between jobs (every job downloads its models inside the exclusive hold), so a model
    family split over two parts is downloaded twice. A family whose download is estimated over max_refetch_min is
    one unit (never split: a long hold beats a second download); a cheaper one may be split by comparison."""
    _, groups = group_items(items)
    timed = [g for g in groups if g["timed"]]
    fams: dict = {}
    for g in timed:
        fams.setdefault(g["family"], []).append(g)  # first-appearance order; plan order within a family
    units = []
    for fam_groups in fams.values():
        if max(fetch_of(g) for g in fam_groups) > max_refetch_min:
            units.append(fam_groups)
        else:
            units += [[g] for g in fam_groups]
    parts, cur = [], []
    for u in units:
        if cur and part_minutes(cur + u, cmin, fetch_of, setup_min) > max_min:
            parts.append(cur)
            cur = []
        cur = cur + u
    if cur:
        parts.append(cur)
    out = [{"mode": "exclusive", "groups": p, "est_min": round(part_minutes(p, cmin, fetch_of, setup_min), 1)}
           for p in parts]
    for p in out:
        p["over"] = p["est_min"] > max_min
    untimed = [g for g in groups if not g["timed"]]
    if untimed:
        out.append({"mode": "shared", "groups": untimed, "over": False,
                    "est_min": round(part_minutes(untimed, cmin, fetch_of, setup_min), 1)})
    return out


def part_trial(cell: dict, tag: str) -> dict:
    """A part's own trial: plan.py's trial construction (one single-client untimed render of the part's first
    cell), so each job warms and gates its own runner on a model it fetches anyway."""
    import copy  # noqa: PLC0415

    import common as C  # noqa: PLC0415

    trial = copy.deepcopy(cell)
    trial.update({"tag": tag, "n": 1, "warmup": 0, "short_n": 0})
    opts = trial.setdefault("options", {})
    opts.pop("parity_probe", None)
    for k in C.CONCURRENT_OPTION_KEYS:
        opts.pop(k, None)
    opts["arm"] = {**(opts.get("arm") or {}), "order": "trial", "aa_of": None, "block": 0, "purpose": "trial"}
    if isinstance(opts.get("target"), dict):
        opts["target"] = {**opts["target"], "concurrent_with": None}
    return trial


def part_spec(spec: dict, cells: list, comp_ids: set, k: int, n: int) -> dict:
    """The VM spec cut to one part: its cells, its comparisons, the Studio prefetch those comparisons load (the
    fetch step downloads only what the part runs)."""
    out = {**spec, "cells": cells, "name": f"{spec.get('name')}:p{k}",
           "plan_vm": {**(spec.get("plan_vm") or {}), "part": k, "parts": n}}
    comps = [c for c in spec.get("comparisons") or [] if c.get("id") in comp_ids]
    out["comparisons"] = comps
    if any("prefetch" in c for c in spec.get("comparisons") or []):
        keep = {x for c in comps for x in c.get("prefetch") or []}
        out["prefetch"] = {kk: v for kk, v in (spec.get("prefetch") or {}).items() if kk in keep}
    return out


def plan_linux_split(args, plan: dict, vm: dict, spec: dict, spec_rel: str, branch: str, base_sha: str,
                     bline_ref: str) -> int:
    """--plan Linux, split into parts bounded by --max-job-min (module docstring)."""
    items = [it for slot in vm["slots"] for it in slot]
    measured = load_measured(args.measured)
    disk = {c.get("id"): float(c["disk_gib"]) for c in plan.get("comparisons") or [] if c.get("disk_gib")}

    def cmin(it):
        return cell_minutes(it, measured, args.default_cell_min)

    def fetch_of(g):
        # no runner keeps a model cache between jobs (README "Runner facts"; every job's preamble logs its uv / pip
        # caches absent), so every part pays its families' downloads in full
        if g["key"] in disk:
            return disk[g["key"]] * args.fetch_min_per_gib
        return args.unknown_fetch_min

    parts = split_parts(items, args.max_job_min, cmin, fetch_of, args.setup_min, args.max_refetch_min)
    if not parts:
        raise SystemExit(f"{args.vm}: no cells to run")
    by_tag = {c["tag"]: c for c in spec["cells"]}
    plan_trial = next((c for c in spec["cells"] if c["tag"].startswith("trial__")), None)
    n_excl = sum(1 for p in parts if p["mode"] == "exclusive")
    made = []
    for k, p in enumerate(parts, 1):
        shared = p["mode"] == "shared"
        suffix = "-shared" if shared else ("" if k == 1 else f"-p{k}")
        out = args.out if not suffix else args.out.parent / f"{args.out.name}{suffix}"
        pbranch = branch + suffix
        tags = [it["tag"] for g in p["groups"] for it in g["items"]]
        first = by_tag[tags[0]]
        if plan_trial and k == 1 and not shared and any(
                by_tag[t].get("card") == plan_trial.get("card") for t in tags):
            trial = plan_trial
        else:
            trial = part_trial(first, f"trial__{args.vm}__{'shared' if shared else f'p{k}'}")
        cells = [trial] + [by_tag[t] for t in tags]
        pspec = part_spec(spec, cells, {g["key"] for g in p["groups"]}, k, len(parts))
        ref = next((t for t in tags if by_tag[t].get("backend") == "studio"), tags[0])
        budget = max(60.0, p["est_min"] * 1.3)
        jobs = [{"id": f"p{k}_cells", "title": f"{vm['target']} part {k}/{len(parts)} {len(tags)} cells (trial first)",
                 "spec": spec_rel, "only": [trial["tag"]] + tags, "head_only": [trial["tag"], ref],
                 "criteria": "no_regression", "preflight_gib": 50, "budget_min": budget,
                 "cell_timeout": args.cell_timeout, "shared": shared}]
        wf, rc = emit_plan_branch(out, pbranch, f"{plan.get('name', 'plan')} part {k}/{len(parts)}", jobs, pspec,
                                  spec_rel, vm, base_sha, bline_ref,
                                  {"part": k, "parts": len(parts), "mode": p["mode"], "est_min": p["est_min"]})
        if rc:
            return rc
        made.append({"part": k, "mode": p["mode"], "dir": str(out), "branch": pbranch, "est_min": p["est_min"],
                     "over_bound": p["over"], "comparisons": [g["key"] for g in p["groups"]], "cells": tags,
                     "trial": trial["tag"], "workflow": str(wf)})
    (args.out / "parts.json").write_text(json.dumps({"vm": args.vm, "max_job_min": args.max_job_min,
                                                     "parts": made}, indent = 1), encoding = "utf-8")
    lines = [f"  part {m['part']} {m['mode']:9s} ~{m['est_min']:.0f} min{' (OVER the bound: one comparison)' if m['over_bound'] else ''}"
             f" {len(m['cells'])} cells -> {m['branch']}  ({m['dir']})" for m in made]
    # --est-min: the part's planned minutes (its job timeout is a ceiling, and push_queue would judge the lane
    # time by it); --long only for a part over the bound (one comparison that cannot be split further)
    submits = "\n".join(f"  python amd_ci/push_queue.py submit --dir {m['dir']} --branch {m['branch']} --no-wait"
                         + (f" --est-min {max(1, round(m['est_min']))}" if m["mode"] == "exclusive" else "")
                         + (" --long" if m["mode"] == "exclusive" and m["over_bound"] else "")
                         for m in made)
    print(f"""wrote {len(made)} branch dirs ({n_excl} exclusive, bound {args.max_job_min:g} min; parts.json in {args.out})
""" + "\n".join(lines) + f"""
base unsloth {base_sha[:12]}, baseline UI {bline_ref}

next (NOT run by this script): one ticket per part, so the exclusive lane's round robin serves other owners
between parts:
{submits}
(a hand push bypasses the queue:
  cd {made[0]['dir']} && git init -q && git checkout -q -b {made[0]['branch']}
  git add -A && git commit -q -m "diffusion_bench {args.vm} part 1 on gfx1151 (Linux)"
  git remote add ooba {HOST_REPO}
  git push -q ooba HEAD:refs/heads/{made[0]['branch']})
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
