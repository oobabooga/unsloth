#!/usr/bin/env python3
"""Create a ready-to-push AMD CI branch for a PR.

Produces a directory containing the toolkit plus one generated workflow, lints
it, and prints the push command. The lint is not optional: it is the step that
turns "a run I will lose in ten minutes" into "a message I read in one second".

  python amd_ci/scaffold.py --pr 9487 --out ci_pr9487 \\
      --tests tests/test_sd_cpp_install.py

  python amd_ci/scaffold.py --pr 9315 --merged --out ci_pr9315 --no-gpu \\
      --tests tests/test_whatever.py

Several PRs / test sets in ONE workflow (one verdict per target; see compose()):

  python amd_ci/scaffold.py --pr 20795,20801 --probe bf16 --out ci_batch --branch amd-ci-batch-x
  python amd_ci/scaffold.py --batch targets.json --out ci_batch --branch amd-ci-batch-x
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shlex
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent

# Must match pytest_probe.py's --subdir default; selftest.py asserts they agree.
PYTEST_SUBDIR = "studio/backend"

# Probe / criteria names that measure time; lint_workflow.py E108 uses the same pattern.
TIMING_MODULE = re.compile(r"perf|bench|timing", re.I)

# `--probe bf16`: the default bf16 differential (bf16 matmul + a tiny LoRA step against fp32, unsloth's
# is_bfloat16_supported()), judged by criteria/bf16_no_regression.py.
PROBE_ALIASES = {"bf16": ("amd_ci/probes/bf16_probe.py", "amd_ci/criteria/bf16_no_regression.py")}

# Keys a --batch target may set; everything else is a flag shared by every target.
TARGET_KEYS = ("pr", "repo", "tests", "test_root", "probe", "criteria", "probe_args", "merged", "patch", "patch_base",
               "label")
# Workflow-level env the templates set per PR; a multi-target workflow moves them onto each job / step.
TARGET_ENV = ("PR", "UPSTREAM", "MERGED", "PATCH_BASE", "PATCH_FILE", "PATCH_SHA256")


def _upstream_url(repo):
    """states.py clones UPSTREAM as given: an owner/name must become a URL."""
    return repo if "://" in repo or repo.startswith("git@") else f"https://github.com/{repo}"


def _repo_name(repo) -> str:
    """owner/name of a --repo value (URL, git@ or owner/name), lower case, no .git."""
    m = re.search(r"([A-Za-z0-9_.-]+)[/:]([A-Za-z0-9_.-]+?)(?:\.git)?/?$", str(repo))
    return f"{m.group(1)}/{m.group(2)}".lower() if m else str(repo).lower()


def is_zoo(repo) -> bool:
    """A PR of unslothai/unsloth-zoo: no install.sh, so the zoo profile provisions the environment."""
    return _repo_name(repo).split("/")[-1] in ("unsloth-zoo", "unsloth_zoo")


def is_unsloth(repo) -> bool:
    return _repo_name(repo) == "unslothai/unsloth"


def default_test_root(repo) -> str:
    """pytest_probe's --subdir when --test-root is not given: Studio's backend for unslothai/unsloth (the
    toolkit's original target), the checkout root for any other repo (unsloth-zoo keeps its tests in tests/)."""
    return PYTEST_SUBDIR if is_unsloth(repo) else "."


def is_pytest_probe(probe) -> bool:
    """The shipped pytest probe, by file name: `subnormal_pytest_probe.py` is someone's own probe, and handing
    it the pytest probe's `--tests` failed at its argparse (2026-12-06, pr21740)."""
    return Path(str(probe)).name == "pytest_probe.py"


def is_diffusion_probe(probe) -> bool:
    return Path(str(probe)).as_posix().endswith("diffusion_bench/amd/diffusion_probe.py")


def criteria_mode(criteria) -> str:
    """The criteria module's MODE (regression / differential), read from its text; by name when unreadable."""
    for cand in (Path(str(criteria)), ROOT.parent / str(criteria)):
        try:
            m = re.search(r"(?m)^MODE\s*=\s*[\"'](\w+)[\"']", cand.read_text(encoding = "utf-8"))
        except OSError:
            continue
        if m:
            return m.group(1)
    return "differential" if "differential" in Path(str(criteria)).name else "regression"


def diffusion_state_only_problem(a) -> str | None:
    """scaffold_diffusion.py's --state-only refusal for every scaffold of the diffusion probe. 12-13: six ws81
    Windows diffusion runs called scaffold.py directly (base 1 cell, head 5-7) and could only end INCONCLUSIVE."""
    if not is_diffusion_probe(a.probe) or os.environ.get("AMD_CI_STATE_ONLY_CHECKED") == "1":
        return None
    sys.path.insert(0, str(ROOT.parent / "diffusion_bench" / "amd"))
    try:
        import scaffold_diffusion  # noqa: PLC0415
    except Exception:   # the diffusion kit is not shipped beside this toolkit: nothing to compare against
        return None
    try:
        return scaffold_diffusion.state_only_problem(shlex.split(a.probe_args or ""), [], criteria_mode(a.criteria))
    except Exception:
        return None


# Checks against GitHub's raw file host (no API quota): a --patch whose base no local clone holds, and pytest
# --tests paths at the PR head. Off with AMD_CI_SCAFFOLD_REMOTE_CHECK=0 (default: AMD_CI_SCAFFOLD_DETECT's value).
def remote_checks_on() -> bool:
    return os.environ.get("AMD_CI_SCAFFOLD_REMOTE_CHECK", os.environ.get("AMD_CI_SCAFFOLD_DETECT", "1")) != "0"


def _owner_repo(repo) -> str | None:
    m = re.search(r"github\.com[/:]([^/\s]+/[^/\s]+?)(?:\.git)?/?$", str(repo)) or \
        re.fullmatch(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", str(repo))
    return m.group(1) if m else None


def raw_file(repo, ref: str, path: str, timeout: float = 20):
    """bytes of `path` at `ref`, False when it does not exist there, None when GitHub could not be asked."""
    import urllib.error  # noqa: PLC0415
    import urllib.parse  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415
    o = _owner_repo(repo)
    if not o:
        return None
    url = f"https://raw.githubusercontent.com/{o}/{ref}/{urllib.parse.quote(path.lstrip('/'))}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers = {"User-Agent": "amd-ci-scaffold"}),
                                    timeout = timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        return False if e.code == 404 else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def patch_applies_remote(patch: Path, base: str, repo, fetch = raw_file) -> tuple[str, str]:
    """("ok" | "fail" | "skip", detail): `git apply --check` of the patch over the files it touches, fetched at
    `base` from GitHub. For when no local clone holds `base` (patch_applies_locally said skip): 12-13 two ws81
    Windows runs failed Resolve states on a patch that no longer applied there."""
    diff = Path(patch).read_text(encoding = "utf-8", errors = "replace")
    if "GIT binary patch" in diff:
        return "skip", "binary patch: not checked remotely"
    olds = sorted(set(re.findall(r"(?m)^--- a/(\S+)", diff)))
    if len(olds) > 80:
        return "skip", f"{len(olds)} files: not fetched for a remote check"
    with tempfile.TemporaryDirectory() as td:
        for rel in olds:
            got = fetch(repo, base, rel)
            if got is None:
                return "skip", f"GitHub could not be read for {rel} at {base[:12]}"
            if got is False:
                continue   # absent at the base: git apply names it ("does not exist")
            dest = Path(td) / rel
            dest.parent.mkdir(parents = True, exist_ok = True)
            dest.write_bytes(got)
        subprocess.run(["git", "init", "-q", td], capture_output = True)
        ap = subprocess.run(["git", "-C", td, "apply", "--check", str(Path(patch).resolve())],
                            capture_output = True, text = True, errors = "replace")
    if ap.returncode != 0:
        return "fail", f"GitHub {_owner_repo(repo)}@{base[:12]}\n{ap.stderr.strip()}"
    return "ok", f"GitHub {_owner_repo(repo)}@{base[:12]} ({len(olds)} file(s))"


def patch_paths(patch) -> set[str]:
    """Repo-relative paths a --patch adds or changes (its `+++ b/<path>` lines); empty when unreadable."""
    try:
        text = Path(patch).read_text(encoding = "utf-8", errors = "replace")
    except (OSError, TypeError):
        return set()
    out = set()
    for line in text.splitlines():
        if line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            path = line[4:].split("\t", 1)[0].strip()
            out.add(path[2:] if path.startswith("b/") else path)
    return out


def tests_root_problem(a, fetch = raw_file) -> str | None:
    """For the pytest probe on a PR: a --tests file missing under --test-root at the PR head but present at
    another root is the HARNESS of 12-13 pr23236 (tests/ at the checkout root, scaffolded under studio/backend),
    caught before the push. With --patch, a file the patch adds counts as present at the head too (12-18 pr24256:
    6 exclusive Linux runs went INCONCLUSIVE on this, all patched heads, which the check used to skip). Only file
    paths are checked; an unreadable GitHub checks nothing."""
    if not is_pytest_probe(a.probe) or not str(a.pr or "").isdigit() or int(a.pr) <= 0:
        return None
    patched = patch_paths(a.patch) if getattr(a, "patch", None) else set()
    root = (getattr(a, "test_root", None) or default_test_root(a.repo)).strip("/")
    ref = f"refs/pull/{a.pr}/head"

    def exists(path):
        return True if path in patched else fetch(a.repo, ref, path)

    for t in a.tests:
        rel = t.split("::", 1)[0]
        if not rel.endswith(".py"):
            continue
        here = rel if root in ("", ".") else f"{root}/{rel}"
        got = exists(here)
        if got is not False:
            continue   # present, or unknown
        for alt_root in (".", PYTEST_SUBDIR):
            alt = rel if alt_root == "." else f"{alt_root}/{rel}"
            if alt_root.strip("/") in (root or ".", ) or alt == here:
                continue
            if exists(alt) not in (False, None):
                return (f"--tests {rel} does not exist under --test-root {root or '.'} at PR {a.pr}'s head"
                        f"{' or in its --patch' if patched else ''}, but {alt} does: scaffold with --test-root {alt_root}")
    return None
    root = (getattr(a, "test_root", None) or default_test_root(a.repo)).strip("/")
    ref = f"refs/pull/{a.pr}/head"
    for t in a.tests:
        rel = t.split("::", 1)[0]
        if not rel.endswith(".py"):
            continue
        here = rel if root in ("", ".") else f"{root}/{rel}"
        got = fetch(a.repo, ref, here)
        if got is not False:
            continue   # present, or unknown
        for alt_root in (".", PYTEST_SUBDIR):
            alt = rel if alt_root == "." else f"{alt_root}/{rel}"
            if alt_root.strip("/") in (root or ".", ) or alt == here:
                continue
            if fetch(a.repo, ref, alt) not in (False, None):
                return (f"--tests {rel} does not exist under --test-root {root or '.'} at PR {a.pr}'s head, but "
                        f"{alt} does: scaffold with --test-root {alt_root}")
    return None


# unsloth-zoo PRs (scaffold.py --repo unslothai/unsloth-zoo). The zoo has no install.sh, a bare `pip install torch`
# resolves PyPI's CUDA build, and unsloth_zoo refuses to import unless unsloth is (or UNSLOTH_IS_PRESENT=1). So a
# plain venv gets ROCm torch from AMD's gfx1151 index (the one install.sh routes Strix Halo to), unsloth from main
# and the zoo PR's head tree; the differential puts each state's own zoo tree first on PYTHONPATH.
ZOO_ROCM_INDEX = "https://repo.amd.com/rocm/whl/gfx1151/"
ZOO_UNSLOTH = "unsloth @ git+https://github.com/unslothai/unsloth@main"
ZOO_ENV = {"UNSLOTH_IS_PRESENT": "1"}


# The ROCm torch venv of a custom job comes from lib/host_cache.py: a clone of this machine's pre-built venv for
# (interpreter, index, spec), built on the first miss with the same two passes the step used to run inline (the
# torch packages from AMD's index ONLY with --no-deps and pip.conf off, so PyPI's CUDA torch can never win; then
# their plain dependencies, PyPI allowed, under the pin). lint W108 flags a torch install that bypasses it.
TORCH_VENV_COMMENT = (
    "          # ROCm torch venv cloned from this machine's pre-built one (lib/host_cache.py torch-venv; built on a\n"
    "          # miss: torch from AMD's index ONLY with --no-deps, then its plain dependencies under the pin).\n")


def zoo_linux_step(name: str, gate: bool) -> str:
    """The Linux environment step of a zoo PR (`gate`: the gpu job's real gate, with torch)."""
    check = ('          "$PY" "$GITHUB_WORKSPACE/amd_ci/lib/gate.py" --require rocm gpu \\\n'
             '            --expect-arch gfx1151 --min-gpus 1 --out "$AMD_CI_WORK/out/host.json"\n') if gate else (
             '          "$PY" -c "import sys, torch; print(\'torch\', torch.__version__, \'hip\', torch.version.hip); '
             'sys.exit(0 if torch.version.hip else 1)" \\\n'
             '            || { echo "FATAL: the venv torch is not a ROCm build"; exit 1; }\n')
    return (
        f"      - name: {name}\n"
        "        timeout-minutes: 60\n"
        "        run: |\n"
        "          set -euo pipefail\n"
        "          # unsloth-zoo PR: no install.sh here. ROCm torch from AMD's gfx1151 index, unsloth from main, the\n"
        "          # zoo PR's head tree; each state's own zoo tree comes first on PYTHONPATH in the differential.\n"
        f"          ROCM_INDEX=\"${{AMD_CI_ROCM_INDEX:-{ZOO_ROCM_INDEX}}}\"\n"
        + TORCH_VENV_COMMENT +
        "          python3 \"$GITHUB_WORKSPACE/amd_ci/lib/host_cache.py\" torch-venv --python python3 \\\n"
        "            --dest \"$AMD_CI_WORK/venv\" --index \"$ROCM_INDEX\" --extra-index https://pypi.org/simple \\\n"
        "            --spec \"torch torchvision\" --pins-out \"$AMD_CI_WORK/torch_pins.txt\"\n"
        "          PY=\"$AMD_CI_WORK/venv/bin/python\"\n"
        + check +
        "          \"$PY\" \"$GITHUB_WORKSPACE/amd_ci/lib/constraints.py\" --out \"$AMD_CI_WORK/constraints.txt\" --github-env\n"
        "          export PIP_CONSTRAINT=\"$AMD_CI_WORK/constraints.txt\" UV_CONSTRAINT=\"$AMD_CI_WORK/constraints.txt\"\n"
        "          # The zoo PR's dependencies (from its head tree), then unsloth main; its own dependencies when they\n"
        "          # resolve under the torch pin, else without them (the setup check imports unsloth either way).\n"
        "          \"$PY\" -m pip install -q \"$AMD_CI_WORK/states/head\"\n"
        f"          \"$PY\" -m pip install -q \"{ZOO_UNSLOTH}\" \\\n"
        f"            || \"$PY\" -m pip install -q --no-deps \"{ZOO_UNSLOTH}\"\n"
        "          \"$PY\" -m pip install -q pytest pytest-asyncio pytest-timeout\n"
        "          echo \"AMD_CI_PY=$PY\" >> \"$GITHUB_ENV\"\n"
        "\n")


# --windows with an unsloth-zoo PR, after --windows-rocm-torch's install and gate ($py, $states set there).
ZOO_WINDOWS_TAIL = (
    "          # unsloth-zoo PR: the zoo head tree's dependencies, then unsloth from main (each state's own zoo\n"
    "          # tree comes first on PYTHONPATH in the differential).\n"
    "          & $py -m pip install -q \"$($states.paths.head)\"\n"
    "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
    f"          & $py -m pip install -q \"{ZOO_UNSLOTH}\"\n"
    f"          if ($LASTEXITCODE -ne 0) {{ & $py -m pip install -q --no-deps \"{ZOO_UNSLOTH}\" }}\n"
    "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n")


def add_job_env(text: str, keys: tuple[str, ...], env: dict[str, str]) -> str:
    """`env` on each job named in `keys` (merged into its own env: block)."""
    head, jobs = split_jobs(text)
    return head + "".join(_with_job_env(block, env) if key in keys else block for key, block in jobs)


def replace_step(text: str, job: str, name: str, step: str) -> str:
    """Replace the step `name` of job `job` (up to its next step) with `step`."""
    head, jobs = split_jobs(text)
    out, hit = [], False
    for key, block in jobs:
        if key == job:
            anchor = f"      - name: {name}\n"
            start = block.find(anchor)
            if start >= 0:
                nxt = re.search(r"(?m)^      - ", block[start + len(anchor):])
                end = start + len(anchor) + nxt.start() if nxt else len(block)
                block, hit = block[:start] + step + block[end:], True
        out.append(block)
    if not hit:
        raise SystemExit(f"template has no `{name}` step in the {job} job to replace")
    return head + "".join(out)


def probe_argv_problem(src: str, argv: list[str]) -> str | None:
    """Why a probe whose source is `src` would reject the flags differential.py hands it (`argv`), else None.
    Only for a probe that parses with a strict `parse_args()`: `parse_known_args` or no argparse accepts them."""
    if "parse_known_args" in src or not re.search(r"\.parse_args\(", src):
        return None
    defined = set(re.findall(r"""["'](--[A-Za-z0-9][\w-]*)["']""", src))
    for flag in (a.split("=", 1)[0] for a in argv if a.startswith("--")):
        if not any(d.startswith(flag) for d in defined):   # argparse also takes an unambiguous prefix
            return (f"passes {flag} to a probe whose argparse defines no {flag}; it would exit 2 at "
                    f"`unrecognized arguments` inside the job. Define it in the probe, switch it to "
                    f"parse_known_args(), or drop it from --probe-args / --tests")
    return None


def shared_gpu_job(text: str) -> str:
    """The gpu job without the shared concurrency group, marked so capability.py and lint see it.

    The group holds one runner plus one waiter and a third arrival evicts the waiter, so
    under contention a queued correctness probe can be cancelled indefinitely. Dropping it
    trades exclusivity (a co-tenant may share the card) for starting at all.
    """
    head, sep, gpu_job = text.partition("  gpu:")
    block = re.search(r"    # A shared constant, deliberately:.*?\n    concurrency:\n"
                      r"      group: amd-ci-gfx1151-gpu\n      cancel-in-progress: false\n",
                      gpu_job, re.S)
    if not sep or not block:
        raise SystemExit("template has no concurrency group in the gpu job to drop")
    rest = gpu_job[block.end():]
    note = ("    # --shared-gpu: no concurrency group, so a co-tenant may share the card.\n"
            "    # Correctness only; capability.py reports `exclusive_gpu` as a gap.\n")
    if rest.startswith("    env:\n"):
        gpu_job = gpu_job[:block.start()] + note + "    env:\n      AMD_CI_SHARED_GPU: \"1\"\n" + rest[len("    env:\n"):]
    else:
        gpu_job = gpu_job[:block.start()] + note + "    env:\n      AMD_CI_SHARED_GPU: \"1\"\n" + rest
    gpu_job = gpu_job.replace("GPU measurement (exclusive)", "GPU check (shared GPU)", 1)
    return head + sep + gpu_job


# After a Windows torch install: pin the torch family, gate WITH torch, then the AMD setup check on the
# base tree (bf16 matmul + LoRA step; unsloth __UNSLOTH__).
WINDOWS_TORCH_TAIL = (
    "          & $py \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\constraints.py\" --out \"$env:AMD_CI_WORK\\constraints.txt\" --github-env\n"
    "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
    "          $env:PIP_CONSTRAINT = \"$env:AMD_CI_WORK\\constraints.txt\"\n"
    "          & $py \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\gate.py\" --require rocm gpu --expect-arch gfx1151 `\n"
    "            --min-gpus 1 --out \"$env:AMD_CI_WORK\\out\\host_torch.json\"\n"
    "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
    "          $states = Get-Content \"$env:AMD_CI_WORK\\out\\states.json\" -Raw -Encoding UTF8 | ConvertFrom-Json\n"
    "          & $py \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\amd_setup_check.py\" --python $py --unsloth __UNSLOTH__ `\n"
    "            --checkout $states.paths.base --out \"$env:AMD_CI_WORK\\out\\setup_check.json\"\n"
    "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n")


def windows_torch_tail(unsloth: str, before_setup_check: str = "") -> str:
    """WINDOWS_TORCH_TAIL for `--unsloth <unsloth>`, with `before_setup_check` (the zoo installs) spliced in
    before the AMD setup check, so a required unsloth is installed by the time it is checked."""
    anchor = "          & $py \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\amd_setup_check.py\""
    assert anchor in WINDOWS_TORCH_TAIL
    return WINDOWS_TORCH_TAIL.replace("__UNSLOTH__", unsloth).replace(anchor, before_setup_check + anchor, 1)


# --windows-studio: the head tree's own Windows installer builds the venv (ROCm torch on gfx1151 and
# unsloth, out of the box), as a run on these boxes did in about 160 s.
WINDOWS_STUDIO_STEP = (
    "      - name: Studio environment (head tree's Windows installer)\n"
    "        timeout-minutes: 60\n"
    "        run: |\n"
    "          $ErrorActionPreference = \"Continue\"\n"
    "          # One job runs per runner: stop orphans of a cancelled earlier run (bounded to the work dirs).\n"
    "          & \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\windows_preclean.ps1\"\n"
    "          $env:UNSLOTH_STUDIO_HOME = \"$env:AMD_CI_WORK\\studio\"\n"
    "          Add-Content -Path $env:GITHUB_ENV -Value \"UNSLOTH_STUDIO_HOME=$env:UNSLOTH_STUDIO_HOME\"\n"
    "          $states = Get-Content \"$env:AMD_CI_WORK\\out\\states.json\" -Raw -Encoding UTF8 | ConvertFrom-Json\n"
    "          Push-Location $states.paths.head\n"
    "          & powershell -NoProfile -ExecutionPolicy Bypass -File \".\\install.ps1\" --local --skip-autostart --no-rollback *>&1 |\n"
    "            Tee-Object -FilePath \"$env:AMD_CI_WORK\\out\\studio_install.log\" | Select-Object -Last 40 | Out-String | Write-Host\n"
    "          $irc = $LASTEXITCODE\n"
    "          Pop-Location\n"
    "          Write-Host \"install.ps1 exit $irc\"\n"
    "          if ($irc -ne 0) { Write-Host \"FATAL: install.ps1 failed; out\\studio_install.log has the whole log\"; exit $irc }\n"
    "          $py = \"$env:UNSLOTH_STUDIO_HOME\\unsloth_studio\\Scripts\\python.exe\"\n"
    "          if (-not (Test-Path -LiteralPath $py)) {\n"
    "            Write-Host \"FATAL: no Studio venv at $py (installer exit $irc); out\\studio_install.log has the whole log\"\n"
    "            exit 1\n"
    "          }\n"
    "          & $py -m pip --version *> $null\n"
    "          if ($LASTEXITCODE -ne 0) { & $py -m ensurepip -q }\n")


def refresh_toolkit(dest: Path) -> list[str]:
    """Copy the toolkit into `dest` (the branch's amd_ci/), overwriting its own files and keeping every
    other file there: a probe, criteria or patch someone added to an existing dir is theirs. This used
    to `rmtree(dest)` first, which deleted them without a word. Returns the kept files."""
    def ignore(d, names):
        skip = set(shutil.ignore_patterns("__pycache__", "*.pyc")(d, names))
        return skip | ({"templates"} if Path(d) == ROOT else set())
    shipped = {p.relative_to(ROOT) for p in ROOT.rglob("*") if p.is_file()}
    kept = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*")
                  if p.is_file() and p.relative_to(dest) not in shipped
                  and "__pycache__" not in p.parts and p.suffix != ".pyc") if dest.is_dir() else []
    shutil.copytree(ROOT, dest, ignore = ignore, dirs_exist_ok = True)
    (dest / "templates").mkdir(exist_ok = True)
    for name in ("workflow.yml", "workflow_windows.yml"):
        shutil.copy(ROOT / "templates" / name, dest / "templates" / name)
    return kept


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pr", default = None,
                    help = "PR number, or several comma separated (A,B,C): one workflow, one verdict per PR")
    ap.add_argument("--batch", type = Path, default = None, metavar = "FILE",
                    help = "JSON list of targets (or {\"targets\": [...]}), each a dict of "
                           + ", ".join(TARGET_KEYS) + "; unset keys take the command line's values")
    ap.add_argument("--repo", default = "https://github.com/unslothai/unsloth",
                    help = "repository the PR belongs to (states.py clones it). unslothai/unsloth-zoo selects the "
                           "zoo profile: no install.sh; a venv with ROCm torch (AMD's gfx1151 index), unsloth from "
                           "main and the zoo head, UNSLOTH_IS_PRESENT=1, tests from the checkout root")
    ap.add_argument("--no-studio", action = "store_true",
                    help = "Linux GPU job: skip `install.sh --local` and run the probe on the "
                           "runner's python3. For PRs outside unslothai/unsloth, whose probe "
                           "needs no Studio venv; torch-derived capabilities then read "
                           "UNDETERMINED, so the criteria gates must prove the GPU was used.")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--branch", default = None)
    ap.add_argument("--merged", action = "store_true")
    ap.add_argument("--patch", type = Path, default = None,
                    help = "head = --patch-base plus this git diff (a fix that is not a PR yet); base = "
                           "--patch-base. Linux and --windows. The diff rides in the branch under amd_ci/patches/, "
                           "byte-exact (the branch's .gitattributes turns off CRLF conversion, and states.py checks "
                           "its sha256 before applying it).")
    ap.add_argument("--patch-base", default = None, help = "full commit SHA the --patch applies to")
    ap.add_argument("--overlay", type = Path, action = "append", default = [], metavar = "DIR",
                    help = "copy DIR's files on top of the branch's amd_ci/ (your probes/, criteria/, patches/), "
                           "after the toolkit. Keep custom probes in a dir of your own and pass it here, instead "
                           "of editing a generated or shared amd_ci/ tree. Repeatable; later wins.")
    ap.add_argument("--tests", nargs = "*", default = ["tests/"])
    ap.add_argument("--test-root", default = None, metavar = "DIR",
                    help = "pytest probe: directory of the checkout --tests is relative to and pytest runs in "
                           f"(the probe's --subdir). Default: {PYTEST_SUBDIR} for unslothai/unsloth, the checkout "
                           "root (.) for any other --repo (unsloth-zoo included)")
    ap.add_argument("--probe", default = "amd_ci/probes/pytest_probe.py",
                    help = "probe path, or `bf16` for the bf16 differential (probes/bf16_probe.py + "
                           "criteria/bf16_no_regression.py)")
    ap.add_argument("--criteria", default = "amd_ci/criteria/pytest_no_regression.py")
    ap.add_argument("--probe-args", default = "")
    ap.add_argument("--windows", action = "store_true",
                    help = "target the WINDOWS half of the pool: emits "
                           "`runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]` "
                           "with `shell: powershell`, the PowerShell preamble, and a "
                           "linux-control job that differs only in the OS label so a stall "
                           "can be read as 'no matching runner' rather than 'busy pool'. "
                           "Non-Docker workloads only: docker is not installed on any of "
                           "the four Windows boxes.")
    ap.add_argument("--linux-only", action = "store_true",
                    help = "do not add the Windows leg on its own. Without it, a PR whose changed files, diff or title "
                           "look Windows-relevant (pr_review/pr_topics.py's windows topic: .ps1, os.name == 'nt', "
                           "sys.platform / platform.system() Windows checks, windows paths or titles) also gets a "
                           "Windows 11 branch (--windows-studio; --windows-rocm-torch for unsloth-zoo) at <out>_win, "
                           "<branch>-win: the same gfx1151 hardware, the only real-GPU Windows check besides the "
                           "remote RTX 5090 box")
    ap.add_argument("--no-gpu", action = "store_true",
                    help = "drop the GPU job; use when nothing needs measuring")
    ap.add_argument("--no-suites", action = "store_true")
    ap.add_argument("--shared-gpu", action = "store_true",
                    help = "Linux GPU job: drop the shared `amd-ci-gfx1151-gpu` concurrency group "
                           "so the job starts as soon as a runner is free instead of waiting "
                           "behind (and being evicted by) every other branch's measurement. For "
                           "correctness probes only (decisions, dtypes, losses, crashes): the card "
                           "may have a co-tenant, so capability.py reports `exclusive_gpu` as a gap "
                           "and timing / throughput / peak-memory numbers are not evidence. "
                           "Refused for timing probes and criteria.")
    ap.add_argument("--spoof-devices", type = int, default = 0, metavar = "N",
                    help = "present N EXTRA HIP devices to torch via LD_PRELOAD, so "
                           "multi-GPU code paths become reachable on this one-GPU "
                           "runner. The extra devices are the real GPU wearing other "
                           "numbers: good for selection and index logic, useless for "
                           "sharding, throughput or collectives. capability.py is told "
                           "and forces multi_gpu to stay UNMET, so the verdict still "
                           "declares the gap. See lib/device_multiplier.py.")
    ap.add_argument("--spoof-nvidia", action = "store_true",
                    help = "present the AMD GPU as an NVIDIA one (torch.version, device "
                           "name / capability, a fake nvidia-smi) so NVIDIA-only branches, "
                           "Windows + NVIDIA included, become reachable. Linux and "
                           "--windows. Wiring only: capability.py keeps `nvidia` UNMET "
                           "and names the spoof. See lib/nvidia_identity.py.")
    ap.add_argument("--windows-rocm-torch", default = None, metavar = "SPEC",
                    help = "--windows: install these requirement specs (space separated) from AMD's multi-arch ROCm "
                           "index into the job venv, e.g. 'torch[device-gfx1151]==2.11.0+rocm7.14.0 "
                           "torchvision[device-gfx1151]==0.26.0+rocm7.14.0', then gate on them with "
                           "--require rocm gpu --expect-arch gfx1151: the job FAILS when the box has no working ROCm "
                           "torch rather than measuring nothing.")
    ap.add_argument("--windows-studio", action = "store_true",
                    help = "--windows: build the job venv with the head tree's own install.ps1 (Studio, ROCm torch "
                           "on gfx1151, unsloth), pin its torch family, and run the AMD setup check with unsloth "
                           "required. About 3 min of setup; the plain template has no torch at all.")
    ap.add_argument("--one-job", action = "store_true",
                    help = "with --shared-gpu and several targets: run them serially in ONE gpu_batch job (install "
                           "once, per-target resolve isolation, batch summary) instead of one job per target. "
                           "Exclusive Linux batches always do this.")
    ap.add_argument("--no-setup-check", action = "store_true",
                    help = "drop the AMD setup check (bf16 matmul + LoRA step + unsloth on the base tree) that "
                           "every Linux GPU job runs after install")
    ap.add_argument("--timeout-minutes", type = int, default = None,
                    help = "timeout of the measuring job (gpu on Linux, windows on Windows); template default 120")
    ap.add_argument("--rerun", action = "store_true",
                    help = "re-scaffold an earlier scaffold.py output in place (same --out, same branch, its .git "
                           "kept so push_queue commits on top) and bump its attempt number, shown in the run name "
                           "as `(attempt N)`; refused unless --out holds only this toolkit's own workflow + manifest")
    ap.add_argument("--diagnostic", action = "store_true",
                    help = "mark the run informational (a diagnostic arm, a trace): announce.py reports the outcome "
                           "as DIAGNOSTIC and keeps the job green whatever the verdict, as long as the "
                           "differential completed; a missing verdict is still a HARNESS_ERROR")
    return ap


def load_targets(args) -> list[dict]:
    """The targets one workflow covers: --batch FILE, else --pr A,B,C, else the single --pr."""
    if args.batch:
        doc = json.loads(args.batch.read_text(encoding = "utf-8"))
        raw = doc.get("targets") if isinstance(doc, dict) else doc
        if not isinstance(raw, list) or not raw:
            raise SystemExit(f"--batch {args.batch}: expected a non-empty list of targets")
        out = []
        for i, t in enumerate(raw, 1):
            if not isinstance(t, dict) or "pr" not in t:
                raise SystemExit(f"--batch target {i}: a dict with at least `pr`")
            unknown = sorted(set(t) - set(TARGET_KEYS))
            if unknown:
                raise SystemExit(f"--batch target {i}: unknown keys {unknown}; allowed {list(TARGET_KEYS)}")
            out.append(dict(t))
        return out
    if args.pr is None:
        raise SystemExit("--pr (or --batch) is required")
    prs = [x.strip() for x in str(args.pr).split(",") if x.strip()]
    if not prs or not all(x.isdigit() for x in prs):
        raise SystemExit(f"--pr {args.pr!r}: expected a number or numbers separated by commas")
    return [{"pr": int(x)} for x in prs]


def target_args(args, t: dict, index: int):
    """A copy of the command line's args with one target's keys applied."""
    a = copy.copy(args)
    a.pr = int(t["pr"])
    for k in ("repo", "test_root", "probe", "criteria", "probe_args", "merged", "patch_base"):
        if k in t:
            setattr(a, k, t[k])
    if "tests" in t:
        a.tests = t["tests"].split() if isinstance(t["tests"], str) else list(t["tests"])
    if "patch" in t:
        a.patch = Path(t["patch"]) if t["patch"] else None
    if a.probe in PROBE_ALIASES:
        a.probe, alias_criteria = PROBE_ALIASES[a.probe]
        if "criteria" not in t and args.criteria == build_parser().get_default("criteria"):
            a.criteria = alias_criteria
    a.test_root = a.test_root or default_test_root(a.repo)
    a.label = str(t.get("label") or f"t{index}")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", a.label):
        raise SystemExit(f"target label {a.label!r}: letters, digits, _ and - only (it names jobs and artifacts)")
    if a.label.lower() in RESERVED_LABELS:
        raise SystemExit(f"target label {a.label!r} is reserved (a dir of the job's work root); pick another")
    return a


def validate(args) -> None:
    """Per-target refusals (each was a lost run once)."""
    if args.windows_rocm_torch and not args.windows:
        raise SystemExit("--windows-rocm-torch applies to the Windows template; Linux probes install their own torch")
    if args.windows_studio and not args.windows:
        raise SystemExit("--windows-studio applies to the Windows template; the Linux GPU job already installs Studio")
    if args.windows_studio and args.windows_rocm_torch:
        raise SystemExit("--windows-studio installs Studio's own ROCm torch; drop --windows-rocm-torch")
    if args.windows_rocm_torch and not re.fullmatch(r"[A-Za-z0-9_.+=<>\[\], -]+", args.windows_rocm_torch):
        raise SystemExit(f"--windows-rocm-torch {args.windows_rocm_torch!r}: unexpected characters")
    if bool(args.patch) != bool(args.patch_base):
        raise SystemExit("--patch and --patch-base go together")
    if args.patch and args.merged:
        raise SystemExit("--patch compares a commit with itself plus a diff; --merged does not apply")
    if args.patch and not args.patch.is_file():
        raise SystemExit(f"--patch {args.patch}: no such file")
    # Both land unescaped in the workflow's YAML env block and in an unquoted shell word.
    if args.patch and not re.fullmatch(r"[0-9a-f]{40}", args.patch_base):
        raise SystemExit(f"--patch-base {args.patch_base!r}: expected a full 40-hex commit SHA")
    if args.patch and not re.fullmatch(r"[A-Za-z0-9._+-]+", args.patch.name):
        raise SystemExit(f"--patch {args.patch.name!r}: file name may only use letters, digits and ._+-")
    if not re.fullmatch(r"[A-Za-z0-9_.:/@+-]+", str(args.repo)):
        raise SystemExit(f"--repo {args.repo!r}: unexpected characters")
    if args.patch:
        status, detail = patch_applies_locally(args.patch, args.patch_base)
        if status == "skip" and remote_checks_on():
            rstatus, rdetail = patch_applies_remote(args.patch, args.patch_base, args.repo)
            if rstatus != "skip":
                status, detail = rstatus, rdetail
        if status == "fail":
            raise SystemExit(f"--patch {args.patch.name} does not apply at --patch-base {args.patch_base[:12]} "
                             f"(checked in {detail.splitlines()[0]}); the runner's Resolve states step would fail "
                             f"the same way. Regenerate the diff against that commit.\n" + "\n".join(detail.splitlines()[1:6]))
        print(f"patch check: {status} ({detail.splitlines()[0] if detail else ''})", file = sys.stderr)

    # The Linux-template flags name jobs and mechanisms the Windows template does
    # not have. Refusing is deliberate: accepting and ignoring them is how
    # --spoof-devices once silently did nothing while the workflow linted clean.
    if args.windows:
        for flag, value in (("--no-gpu", args.no_gpu), ("--no-suites", args.no_suites),
                            ("--spoof-devices", args.spoof_devices)):
            if value:
                raise SystemExit(
                    f"{flag} applies to the Linux template's jobs, which the Windows "
                    f"template does not have. "
                    + ("The device multiplier is an LD_PRELOAD shim over the HIP runtime "
                       "and has no Windows equivalent, so multi-GPU wiring stays "
                       "unreachable there."
                       if flag == "--spoof-devices" else
                       "The Windows template emits one `windows` job plus a `linux-control` "
                       "job; drop the flag."))

    if args.shared_gpu:
        if args.windows:
            raise SystemExit("--shared-gpu applies to the Linux GPU job; the Windows template "
                             "declares no concurrency group, so it is already shared")
        if args.no_gpu:
            raise SystemExit("--shared-gpu needs the GPU job; drop --no-gpu")
        timing = [m for m in (args.probe, args.criteria) if TIMING_MODULE.search(Path(m).name)]
        if timing:
            raise SystemExit(
                f"--shared-gpu refuses timing modules ({', '.join(timing)}): a co-tenant on the "
                f"card moves the number being measured. Keep the exclusive group for timing.")

    # `--tests` is relative to the probe's --subdir (studio/backend by default),
    # so passing a repo-root path silently doubles the prefix, selects nothing,
    # and burns a run to reach INCONCLUSIVE. Caught here rather than explained.
    root = getattr(args, "test_root", None) or default_test_root(args.repo)
    if root.strip("/") not in ("", ".") and not re.fullmatch(r"[A-Za-z0-9_./-]+", root):
        raise SystemExit(f"--test-root {root!r}: letters, digits and _./- only")
    if is_pytest_probe(args.probe) and root.strip("/") not in ("", "."):
        bad = [t for t in args.tests if t.startswith(root.rstrip("/") + "/")]
        if bad:
            raise SystemExit(
                f"--tests is relative to the probe's --subdir ({root}), so "
                f"{bad[0]!r} resolves to {root}/{bad[0]} and matches nothing. "
                f"Drop the prefix: {bad[0][len(root.rstrip('/')) + 1:]!r}")
    # The same doubling through a custom probe's own `--tests` in --probe-args (12-14 pr23451: a probe built on
    # pytest_probe's --subdir got studio/backend/tests/... and ended INCONCLUSIVE on the runner): strip the prefix.
    if getattr(args, "probe_args", None) and "--tests" in (args.probe_args or ""):
        args.probe_args = strip_subdir_prefix(args.probe_args, root)
    if is_zoo(args.repo) and args.windows and not args.windows_rocm_torch:
        raise SystemExit("--repo unsloth-zoo with --windows needs --windows-rocm-torch SPEC (the zoo imports torch, and "
                         "the plain Windows venv has none); --windows-studio does not apply (the zoo has no install.ps1)")


def strip_subdir_prefix(probe_args: str, root: str) -> str:
    """probe_args with a leading `<subdir>/` removed from each `--tests` value. The subdir is the probe args' own
    --subdir when they pass one, else root (the --test-root / its default). Prints each rewrite to stderr."""
    try:
        toks = shlex.split(probe_args)
    except ValueError:
        return probe_args
    sub = next((toks[i + 1] for i, x in enumerate(toks[:-1]) if x == "--subdir"), None)
    for x in toks:
        if x.startswith("--subdir="):
            sub = x.split("=", 1)[1]
    pref = (sub if sub is not None else root).strip("/")
    if pref in ("", "."):
        return probe_args
    out, changed, in_tests = [], [], False
    for x in toks:
        if x == "--tests":
            in_tests = True
        elif x.startswith("-"):
            in_tests = False
        elif in_tests and x.startswith(pref + "/"):
            changed.append(x)
            x = x[len(pref) + 1:]
        out.append(x)
    if not changed:
        return probe_args
    print(f"scaffold: --probe-args --tests {', '.join(changed)}: dropped the leading {pref}/ (the probe resolves "
          f"--tests under --subdir {pref}, so the full path matched nothing)", file = sys.stderr)
    return shlex.join(out)


def differential_args(args) -> str:
    """What the Differential step passes after differential.py's own flags (probe argv after `--`)."""
    root = getattr(args, "test_root", None) or default_test_root(args.repo)
    subdir = f" --subdir {root}" if root != PYTEST_SUBDIR else ""
    if is_pytest_probe(args.probe):
        diff_args = "-- --tests " + " ".join(args.tests) + subdir
        if args.probe_args:
            diff_args += " " + args.probe_args
        return diff_args
    # differential.py collects probe args as a REMAINDER: without `--` it rejects them.
    return ("-- " + args.probe_args) if args.probe_args.strip() else ""


def toolkit_relative(m: str, out: Path, overlays: list[Path]) -> str:
    """A probe / criteria path the workflow can run: `criteria/x.py` that only exists as the branch's
    amd_ci/criteria/x.py (the toolkit's or an --overlay's) becomes `amd_ci/criteria/x.py`. A run once died at
    `No such file ... criteria/llama_route_unchanged.py` (2026-12-06, pr21802)."""
    if m.startswith(("amd_ci/", "/")) or (out / m).is_file():
        return m
    if (ROOT / m).is_file() or any((d / m).is_file() for d in overlays) or (out / "amd_ci" / m).is_file():
        print(f"note: {m} resolves to amd_ci/{m} in the branch (paths are relative to the branch root)")
        return f"amd_ci/{m}"
    return m


def render(args, branch: str) -> str:
    """One target's workflow text, from the template, with every flag applied."""
    template = ROOT / "templates" / ("workflow_windows.yml" if args.windows else "workflow.yml")

    # The Windows template has ONE Differential step serving whatever probe was
    # chosen, so the pytest probe's `--tests` and a custom probe's args cannot both
    # be spliced in blindly: passing `--tests` to a probe that has no such flag
    # fails at argparse, inside the job, for nothing.
    root = getattr(args, "test_root", None) or default_test_root(args.repo)
    subdir = f" --subdir {root}" if root != PYTEST_SUBDIR else ""
    diff_args = differential_args(args)

    upstream = _upstream_url(args.repo)
    text = template.read_text(encoding = "utf-8")
    text = (text
            .replace("__DIFF_ARGS__", diff_args)
            .replace("__PR__", str(args.pr))
            .replace("__BRANCH__", branch)
            .replace("__MERGED__", "1" if args.merged else "0")
            .replace("__PATCH_BASE__", args.patch_base or "")
            .replace("__PATCH_FILE__", f"amd_ci/patches/{args.patch.name}" if args.patch else "")
            .replace("__PATCH_SHA256__", hashlib.sha256(args.patch.read_bytes()).hexdigest() if args.patch else "")
            .replace("-- --tests __TESTS__\n", f"-- --tests {' '.join(args.tests)}{subdir}\n")
            .replace("__TESTS__", " ".join(args.tests))
            .replace("__PROBE__", args.probe)
            .replace("__CRITERIA__", args.criteria)
            .replace("__PROBE_ARGS__", args.probe_args)
            .replace('UPSTREAM: "https://github.com/unslothai/unsloth"', f'UPSTREAM: "{upstream}"'))
    if f'UPSTREAM: "{upstream}"' not in text:
        raise SystemExit("template has no UPSTREAM line to point at --repo")
    zoo = is_zoo(args.repo)
    if zoo and not args.windows:
        # Both jobs: the suites job ran `bash install.sh --local` (exit 127, the zoo has none) and the gpu job used a
        # CUDA torch (2026-12-06, pr3366 / pr3376). --no-studio is subsumed.
        text = replace_step(text, "suites", "Environment",
                            zoo_linux_step("Environment (unsloth-zoo PR, ROCm torch, unsloth main, zoo head)", False))
        text = replace_step(text, "gpu", "Environment and real gate",
                            zoo_linux_step("Environment and real gate (unsloth-zoo PR, ROCm torch, unsloth main, zoo head)",
                                           True))
        text = add_job_env(text, ("suites", "gpu"), ZOO_ENV)
    if args.no_studio and zoo and not args.windows:
        print("note: --no-studio is implied by the unsloth-zoo profile (no install.sh, a ROCm torch venv)")
    elif args.no_studio:
        if args.windows:
            raise SystemExit("--no-studio applies to the Linux GPU job; the Windows template installs no Studio")
        start = text.find("      - name: Environment and real gate\n")
        end = text.find("      - name: Differential\n", start)
        if start < 0 or end < 0:
            raise SystemExit("template has no `Environment and real gate` step to replace")
        step = (
            "      - name: Environment and host gate (no Studio)\n"
            "        run: |\n"
            "          set -euo pipefail\n"
            "          echo \"AMD_CI_PY=$(command -v python3)\" >> \"$GITHUB_ENV\"\n"
            "          # No torch here, so rocm/gpu read UNDETERMINED: the criteria gates prove the GPU ran.\n"
            "          python3 \"$GITHUB_WORKSPACE/amd_ci/lib/gate.py\" --no-torch --out \"$AMD_CI_WORK/out/host.json\"\n"
            "\n")
        text = text[:start] + step + text[end:]
        # No torch in this job by design: lint E109 reads the declaration instead of demanding a torch install.
        head, sep, gpu_job = text.partition("  gpu:")
        if sep and "\n    env:\n" in gpu_job:
            gpu_job = gpu_job.replace("\n    env:\n", "\n    env:\n      AMD_CI_NO_TORCH: \"1\"\n", 1)
            text = head + sep + gpu_job

    if args.no_setup_check and not args.windows:
        start = text.find("      - name: AMD setup check (bf16, unsloth)\n")
        if start >= 0:
            end = text.find("      - name: ", start + 10)
            text = text[:start] + text[end:]

    if args.spoof_devices:
        if args.no_gpu:
            raise SystemExit("--spoof-devices needs the GPU job; drop --no-gpu")
        # Inserted AFTER the gate step, so the gate still measures the real host, and
        # before Differential, so the probe and everything it spawns inherit it.
        #
        # Into the GPU JOB specifically. The template has a Differential step in both
        # the suites and gpu jobs, and a plain replace(..., 1) lands on the suites one
        # -- which --no-suites then deletes, so the flag silently did nothing and lint
        # reported the workflow clean. Split on the job header first, and assert.
        anchor = "      - name: Differential\n"
        head, sep, gpu_job = text.partition("  gpu:")
        if not sep or anchor not in gpu_job:
            raise SystemExit("template has no Differential step in the gpu job")
        step = (
            "      - name: Present extra HIP devices\n"
            "        run: |\n"
            "          set -euo pipefail\n"
            "          \"$AMD_CI_PY\" \"$GITHUB_WORKSPACE/amd_ci/lib/device_multiplier.py\" \\\n"
            f"            --build-into \"$AMD_CI_WORK/shim\" --extra {args.spoof_devices} --github-env\n"
            "\n")
        gpu_job = gpu_job.replace(anchor, step + anchor, 1)
        text = head + sep + gpu_job
        if "device_multiplier.py" not in text:
            raise SystemExit("failed to insert the device multiplier step")

    if args.spoof_nvidia:
        if args.no_gpu and not args.windows:
            raise SystemExit("--spoof-nvidia needs the GPU job; drop --no-gpu")
        # After the gate (it measures the real host) and immediately before the
        # Differential step of the job that measures: the gpu job on Linux, the one
        # windows job on Windows. Same partition-and-assert as --spoof-devices.
        anchor = "      - name: Differential\n"
        job = "  windows:" if args.windows else "  gpu:"
        head, sep, tail = text.partition(job)
        if not sep or anchor not in tail:
            raise SystemExit(f"template has no Differential step in the{job.rstrip(':')} job")
        if args.windows:
            step = (
                "      - name: Present the GPU as NVIDIA\n"
                "        run: |\n"
                "          $ErrorActionPreference = \"Continue\"\n"
                "          & $env:AMD_CI_PY \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\nvidia_identity.py\" `\n"
                "            --build-into \"$env:AMD_CI_WORK\\nvidia\" --github-env\n"
                "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
                "\n")
        else:
            step = (
                "      - name: Present the GPU as NVIDIA\n"
                "        run: |\n"
                "          set -euo pipefail\n"
                "          \"$AMD_CI_PY\" \"$GITHUB_WORKSPACE/amd_ci/lib/nvidia_identity.py\" \\\n"
                "            --build-into \"$AMD_CI_WORK/nvidia\" --github-env\n"
                "\n")
        text = head + sep + tail.replace(anchor, step + anchor, 1)
        if "nvidia_identity.py" not in text:
            raise SystemExit("failed to insert the NVIDIA identity step")

    if args.windows:
        # Before the venv is (re)built: a cancelled earlier run can leave python processes under the runner's
        # temp dir holding the venv's python.exe, its DLLs (MIOpen.dll: WinError 5 on the reinstall) or gloo ports.
        anchor = '          & $env:AMD_CI_PY -m venv "$env:AMD_CI_WORK\\venv"\n'
        if anchor not in text:
            raise SystemExit("Windows template has no venv line in the Test environment step")
        step = (
            "          # One job runs per runner: stop orphans of a cancelled earlier run (bounded to the work dirs).\n"
            "          & \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\windows_preclean.ps1\"\n")
        text = text.replace(anchor, step + anchor, 1)

    if args.windows_rocm_torch:
        anchor = '          Add-Content -Path $env:GITHUB_ENV -Value "AMD_CI_PY=$py"\n'
        if anchor not in text:
            raise SystemExit("Windows template has no AMD_CI_PY line in the Test environment step")
        # The job venv itself comes from the host cache (a clone of the pre-built ROCm torch venv), replacing the
        # template's plain venv; pytest then installs under the torch pin.
        venv_lines = ('          & $env:AMD_CI_PY -m venv "$env:AMD_CI_WORK\\venv"\n'
                      "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
                      '          $py = "$env:AMD_CI_WORK\\venv\\Scripts\\python.exe"\n'
                      "          & $py -m pip install -q --upgrade pip\n"
                      "          & $py -m pip install -q pytest pytest-asyncio pytest-timeout\n")
        if venv_lines not in text:
            raise SystemExit("Windows template's Test environment step has no venv + pytest lines to replace")
        text = text.replace(venv_lines, (
            "          # --windows-rocm-torch: ROCm torch from AMD's multi-arch index, then the gate WITH torch.\n"
            "          # The gate exits 1 when HIP / gfx1151 is absent: a box without ROCm torch fails, never skips.\n"
            "          # PyPI as the extra index serves torch's plain dependencies (sympy, filelock, ...); the\n"
            "          # `+rocm` local versions pinned here exist only on AMD's index, so PyPI cannot win torch.\n"
            + TORCH_VENV_COMMENT +
            "          & $env:AMD_CI_PY \"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\host_cache.py\" torch-venv --python $env:AMD_CI_PY `\n"
            "            --dest \"$env:AMD_CI_WORK\\venv\" --index https://repo.amd.com/rocm/whl-multi-arch/ `\n"
            f"            --extra-index https://pypi.org/simple --spec \"{args.windows_rocm_torch}\" `\n"
            "            --pins-out \"$env:AMD_CI_WORK\\torch_pins.txt\"\n"
            "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n"
            '          $py = "$env:AMD_CI_WORK\\venv\\Scripts\\python.exe"\n'
            "          & $py -m pip install -q -c \"$env:AMD_CI_WORK\\torch_pins.txt\" pytest pytest-asyncio pytest-timeout\n"), 1)
        step = windows_torch_tail("required" if zoo else "optional", ZOO_WINDOWS_TAIL if zoo else "")
        text = text.replace(anchor, step + anchor, 1)

    if args.windows_studio:
        anchor = "      - name: Test environment\n"
        start = text.find(anchor)
        nxt = re.search(r"(?m)^      - ", text[start + len(anchor):]) if start >= 0 else None
        if start < 0 or nxt is None:
            raise SystemExit("Windows template has no Test environment step to replace")
        # Only that step: a step inserted after it (the NVIDIA identity) stays.
        end = start + len(anchor) + nxt.start()
        text = text[:start] + WINDOWS_STUDIO_STEP + WINDOWS_TORCH_TAIL.replace("__UNSLOTH__", "required") \
            + "          & $py -m pip install -q pytest pytest-asyncio pytest-timeout\n" \
            + "          if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n" \
            + "          Add-Content -Path $env:GITHUB_ENV -Value \"AMD_CI_PY=$py\"\n\n" + text[end:]

    if args.windows and (args.windows_rocm_torch or args.windows_studio):
        # The template declares its plain venv torch-free for lint E109; this one has ROCm torch.
        decl = re.compile(r"    env:\n(?:      #[^\n]*\n)*      AMD_CI_NO_TORCH: \"1\"\n")
        if not decl.search(text):
            raise SystemExit("Windows template has no AMD_CI_NO_TORCH declaration to drop")
        text = decl.sub("", text, count = 1)
    if args.windows and zoo:
        text = add_job_env(text, ("windows",), ZOO_ENV)

    if args.timeout_minutes:
        job = "  windows:" if args.windows else "  gpu:"
        head, sep, tail = text.partition(job)
        if not sep or "    timeout-minutes: 120\n" not in tail:
            raise SystemExit(f"template has no timeout-minutes in the{job.rstrip(':')} job")
        text = head + sep + tail.replace("    timeout-minutes: 120\n",
                                         f"    timeout-minutes: {args.timeout_minutes}\n", 1)

    if args.shared_gpu:
        text = shared_gpu_job(text)

    if args.no_gpu:
        text = text.split("  gpu:")[0].rstrip() + "\n"
    if args.no_suites:
        head, _, tail = text.partition("  suites:")
        text = head + "  gpu:" + tail.partition("  gpu:")[2]

    return text


# ---------------------------------------------------------------------------------------------------
# Several targets in one workflow.
#
# Deliberately NOT a strategy.matrix: (1) a matrix whose legs join the shared GPU concurrency group
# evicts its own third leg (one runner + one waiter per group); (2) `runs-on: ${{ matrix.os }}` hides
# the OS from lint (E106) and from push_queue's OS detection; (3) a timing probe named in
# matrix.include escapes E108; (4) GitHub names matrix jobs "<name> (<values>)", which push_queue's
# job-name matching missed. Literal jobs, one per target, have none of these: every job carries its
# own runs-on, name, env and artifact. Exclusive Linux GPU work is not unrolled into jobs at all: ONE
# `gpu_batch` job takes the group once and runs every target's differential serially.

_JOB_RE = re.compile(r"^  ([A-Za-z0-9_-]+):\n", re.M)


def split_jobs(text: str) -> tuple[str, list[tuple[str, str]]]:
    """(everything up to and including `jobs:`, [(job key, job block text)])."""
    head, sep, body = text.partition("\njobs:\n")
    if not sep:
        raise SystemExit("template has no `jobs:`")
    marks = list(_JOB_RE.finditer(body))
    jobs = [(m.group(1), body[m.start():(marks[i + 1].start() if i + 1 < len(marks) else len(body))])
            for i, m in enumerate(marks)]
    return head + sep + body[:marks[0].start() if marks else len(body)], jobs


def split_steps(block: str) -> tuple[str, list[str]]:
    """(job header up to and including `    steps:`, [step texts])."""
    head, sep, body = block.partition("    steps:\n")
    if not sep:
        raise SystemExit("job has no steps")
    parts = re.split(r"(?m)^(?=      - )", body)
    lead, steps = parts[0], parts[1:]
    return head + sep + lead, steps


def _step_name(step: str) -> str:
    m = re.match(r"      - (?:name: (.*)|uses: (.*))", step)
    return (m.group(1) or m.group(2) or "").strip() if m else ""


def _target_env(text: str) -> dict[str, str]:
    import yaml  # noqa: PLC0415
    env = (yaml.safe_load(text) or {}).get("env") or {}
    return {k: str(env.get(k, "")) for k in TARGET_ENV}


def _env_lines(env: dict[str, str], indent: int) -> str:
    pad = " " * indent
    return "".join(f"{pad}{k}: {json.dumps(v)}\n" for k, v in env.items())


def _with_job_env(block: str, env: dict[str, str]) -> str:
    """Add `env` to a job (merging into its own env: block when it has one)."""
    if "\n    env:\n" in block.split("    steps:\n", 1)[0]:
        return block.replace("\n    env:\n", "\n    env:\n" + _env_lines(env, 6), 1)
    return block.replace("    steps:\n", "    env:\n" + _env_lines(env, 6) + "    steps:\n", 1)


def _with_step_env(step: str, env: dict[str, str]) -> str:
    first, nl, rest = step.partition("\n")
    if re.search(r"(?m)^        env:\n", rest):
        return first + nl + re.sub(r"(?m)^        env:\n", lambda m: m.group(0) + _env_lines(env, 10), rest, count = 1)
    return first + nl + "        env:\n" + _env_lines(env, 10) + rest


def _rename_job(block: str, key: str, label: str, pr) -> str:
    block = re.sub(r"^  [A-Za-z0-9_-]+:\n", f"  {key}:\n", block, count = 1)
    block = re.sub(r'(?m)^(    name: ")', rf"\g<1>[{label}] ", block, count = 1)
    # Preamble work-root names and artifact names stay unique per target.
    block = re.sub(r'(preamble\.(?:sh|ps1)[^\n]*?")pr' + str(pr) + r"-", rf"\g<1>{label}-pr{pr}-", block)
    block = re.sub(r"(?m)^(          name: )pr" + str(pr) + r"-", rf"\g<1>{label}-pr{pr}-", block)
    return block


# Names the batch job's work root already uses; a target label must not shadow them.
RESERVED_LABELS = {"out", "targets", "home", "studio", "bin", "src", "tmp", "shim", "nvidia", "states", "repo", "batch"}


def _batch_paths(step: str, label: str) -> str:
    """Point one target's state / out paths at its own dirs: checkouts under targets/<label> (outside
    the uploaded out/), verdicts under out/<label>/. Shared setup reads $AMD_CI_BOOTSTRAP, the first
    target whose states resolved."""
    return (step
            .replace('--root "$AMD_CI_WORK" ', f'--root "$AMD_CI_WORK/targets/{label}" ')
            .replace("$AMD_CI_WORK/out/states.json", f"$AMD_CI_WORK/out/{label}/states.json")
            .replace("$AMD_CI_WORK/out/gpu", f"$AMD_CI_WORK/out/{label}/gpu"))


def _bootstrap_paths(step: str) -> str:
    return (step
            .replace("$AMD_CI_WORK/states/head", "$AMD_CI_BOOTSTRAP/states/head")
            .replace("$AMD_CI_WORK/states/base", "$AMD_CI_BOOTSTRAP/states/base"))


# A self-hosted job may run 6 h. Shared setup (hardware gate, the 60 min environment step, the setup check) is
# charged once; the summary gets a couple of minutes.
JOB_MAX_MIN = 360
SHARED_SETUP_MIN = 75
SUMMARY_MIN = 2


def batch_budget(header: str, n: int) -> dict:
    """{job, target, resolve, measure} minutes for a serial batch of n targets: each target keeps the
    single-target budget (the template job's timeout) when it fits under JOB_MAX_MIN, else an equal share."""
    m = re.search(r"(?m)^    timeout-minutes: (\d+)$", header)
    requested = int(m.group(1)) if m else 120
    target = min(requested, (JOB_MAX_MIN - SHARED_SETUP_MIN - SUMMARY_MIN) // max(1, n))
    if target < 3:
        raise SystemExit(f"{n} targets do not fit one {JOB_MAX_MIN} min job; split the batch")
    resolve = min(10, max(1, target // 5))
    return {"job": min(JOB_MAX_MIN, SHARED_SETUP_MIN + SUMMARY_MIN + n * target), "target": target,
            "resolve": resolve, "measure": target - resolve}


def gpu_batch_job(targets: list, texts: list[str]) -> str:
    """ONE exclusive job for every target: the group is taken once, the environment is installed once
    (from the first target whose states resolved), and each target's states + differential run serially.

    A target's Resolve step may fail on its own (`continue-on-error`): its Differential is skipped and
    the batch summary reports it MISSING (exit 1). Shared setup failing skips every Differential (they
    require `steps.setup_ready`), so nothing is measured on a broken environment; the summary still runs
    and fails on the missing verdicts."""
    blocks = [dict(split_jobs(t)[1])["gpu"] for t in texts]
    header, steps0 = split_steps(blocks[0])
    labels = ", ".join(f"{a.label} PR {a.pr}" for a in targets)
    header = re.sub(r"^  gpu:\n", "  gpu_batch:\n", header, count = 1)
    kind = "shared GPU" if "AMD_CI_SHARED_GPU" in header else "exclusive"
    header = re.sub(r'(?m)^    name: ".*"$', f'    name: "GPU measurement ({kind}), batch of {len(targets)}, {labels}"',
                    header, count = 1)
    # One job budget, split: shared setup once, then per target a Resolve and a Differential step that each carry
    # their OWN step timeout, so one hung target ends at its deadline and the later targets and the summary still run.
    budget = batch_budget(header, len(targets))
    header = re.sub(r"(?m)^    timeout-minutes: \d+$", f"    timeout-minutes: {budget['job']}", header, count = 1)
    out = [header]
    by_name = [{_step_name(st): st for st in split_steps(b)[1]} for b in blocks]
    ids = {a.label: f"resolve_{k}" for k, a in enumerate(targets, 1)}
    ready_added = False
    for st in steps0:
        name = _step_name(st)
        if name == "Preamble":
            out.append(re.sub(r'preamble\.sh "[^"]*"', 'preamble.sh "batch-gpu"', st))
        elif name == "Resolve states":
            for a, text, named in zip(targets, texts, by_name):
                one = _batch_paths(named["Resolve states"], a.label)
                one = re.sub(r"(?m)^        timeout-minutes: \d+\n", "", one)
                one = one.replace("      - name: Resolve states\n", f"      - name: Resolve states ({a.label}, PR {a.pr})\n"
                                  f"        id: {ids[a.label]}\n"
                                  "        if: ${{ !cancelled() }}\n"
                                  "        continue-on-error: true\n"
                                  f"        timeout-minutes: {budget['resolve']}\n", 1)
                out.append(_with_step_env(one, _target_env(text)))
            env = "".join(f"          RESOLVED_{k}: ${{{{ steps.{ids[a.label]}.outcome }}}}\n"
                          for k, a in enumerate(targets, 1))
            loop = "".join(f"          pick {a.label} \"$RESOLVED_{k}\"\n" for k, a in enumerate(targets, 1))
            out.append("      - name: Select the setup checkout (first target that resolved)\n"
                       "        env:\n" + env +
                       "        run: |\n"
                       "          set -euo pipefail\n"
                       "          pick() {\n"
                       "            if [ \"$2\" = success ] && [ -s \"$AMD_CI_WORK/out/$1/states.json\" ]; then\n"
                       "              echo \"setup checkout: $1\"\n"
                       "              echo \"AMD_CI_BOOTSTRAP=$AMD_CI_WORK/targets/$1\" >> \"$GITHUB_ENV\"\n"
                       "              exit 0\n"
                       "            fi\n"
                       "          }\n" + loop +
                       "          echo \"FATAL: no target's states resolved\"\n"
                       "          exit 1\n\n")
        elif name == "Differential":
            if not ready_added:
                out.append("      - name: Shared setup ready\n        id: setup_ready\n        run: \"true\"\n\n")
                ready_added = True
            for a, named in zip(targets, by_name):
                one = _batch_paths(named["Differential"], a.label)
                one = re.sub(r"(?m)^        timeout-minutes: \d+\n", "", one)
                one = one.replace("      - name: Differential\n", f"      - name: Differential ({a.label}, PR {a.pr})\n"
                                  "        if: ${{ !cancelled() && steps.setup_ready.outcome == 'success' && "
                                  f"steps.{ids[a.label]}.outcome == 'success' }}}}\n"
                                  f"        timeout-minutes: {budget['measure']}\n", 1)
                # Whatever the previous target left running is stopped before this one measures.
                one = one.replace("          set +e\n", "          set +e\n          python3 \"$GITHUB_WORKSPACE/amd_ci/lib/cleanup.py\" "
                                  "--root \"$AMD_CI_WORK\"\n", 1)
                out.append(one)
                # Each finished target uploads its own out/<label>/ at once: a run cancelled or evicted later keeps
                # the targets that already finished (the job's final upload only runs if the job survives).
                out.append(f"      - name: Upload {a.label} (PR {a.pr})\n"
                           "        if: ${{ !cancelled() && steps.setup_ready.outcome == 'success' && "
                           f"steps.{ids[a.label]}.outcome == 'success' }}}}\n"
                           "        uses: actions/upload-artifact@v4\n"
                           "        with:\n"
                           f"          name: batch-gpu-{a.label}\n"
                           f"          path: ${{{{ env.AMD_CI_WORK }}}}/out/{a.label}\n"
                           "          retention-days: 7\n"
                           "          if-no-files-found: ignore\n\n")
            out.append("      - name: Batch summary (one verdict per target)\n"
                       "        if: ${{ !cancelled() }}\n"
                       "        run: |\n"
                       "          set +e\n"
                       "          python3 \"$GITHUB_WORKSPACE/amd_ci/lib/batch_summary.py\" --out-root \"$AMD_CI_WORK/out\" --kind gpu \\\n"
                       "            -- " + " ".join(f"{a.label}={a.pr}" for a in targets) + "\n\n")
        elif name.startswith("uses: actions/upload-artifact") or name.startswith("actions/upload-artifact"):
            out.append(re.sub(r"(?m)^(          name: ).*$", r"\g<1>batch-gpu", st, count = 1))
        else:
            out.append(_bootstrap_paths(st))
    if not ready_added:
        raise SystemExit("gpu job has no Differential step to batch")
    return "".join(out)


def compose(targets: list, texts: list[str], branch: str) -> str:
    """One workflow covering every target (see the section comment above)."""
    a0 = targets[0]
    head, _ = split_jobs(texts[0])
    # The per-PR env moves onto each job (or each batch step); the workflow-level block keeps no target's values.
    head = re.sub(r'(?m)^  (?:' + "|".join(TARGET_ENV) + r'): .*\n', "", head)
    head = re.sub(r"(?m)^  # (?:Set to \"1\" for a PR already merged|Set by scaffold\.py --patch).*\n", "", head)
    head = re.sub(r"(?m)^env:\n(?=\n|jobs:)", "", head)
    prs = ", ".join(str(a.pr) for a in targets)
    head = re.sub(r'(?m)^name: ".*"$', f'name: "AMD CI{" (Windows)" if a0.windows else ""}: validate PRs {prs} '
                  f'({len(targets)} targets)"', head, count = 1)
    head = head.replace("jobs:\n", "# Generated by scaffold.py with several targets: one verdict per target, from its own\n"
                                   "# job (or its own steps of the gpu_batch job), artifact and out/<label>/ dir.\n\njobs:\n", 1)
    jobs: list[str] = []
    exclusive_batch = (not a0.windows and not a0.no_gpu and (not a0.shared_gpu or a0.one_job))
    for a, text in zip(targets, texts):
        env = _target_env(text)
        for key, block in split_jobs(text)[1]:
            if key == "linux-control":
                if a is a0:
                    jobs.append(block)
                continue
            if key == "gpu" and exclusive_batch:
                continue
            jobs.append(_with_job_env(_rename_job(block, f"{key}_{a.label}", a.label, a.pr), env))
    if exclusive_batch:
        jobs.append(gpu_batch_job(targets, texts))
    return head + "".join(j if j.endswith("\n\n") else j.rstrip("\n") + "\n\n" for j in jobs).rstrip("\n") + "\n"


def manifest(args, targets: list, branch: str, mode: str, attempt: int = 1) -> dict:
    """amd_ci_batch.json: what push_queue needs to fold this branch's targets into a packed batch."""
    defaults = build_parser()
    globals_argv: list[str] = []
    for action in defaults._actions:
        dest = action.dest
        if dest in ("help", "out", "branch", "batch", "overlay", "rerun", "linux_only") or dest in TARGET_KEYS:
            continue
        val = getattr(args, dest, None)
        if val == action.default or val in (None, False, [], ""):
            continue
        flag = action.option_strings[-1] if action.option_strings else None
        if not flag:
            continue
        if isinstance(val, bool):
            globals_argv.append(flag)
        else:
            globals_argv += [flag, str(val)]
    return {
        "version": 1, "branch": branch, "os": "windows" if args.windows else "linux", "mode": mode,
        "globals_argv": globals_argv, **({"attempt": attempt} if attempt > 1 else {}),
        # Install profile: packing never folds a zoo target (own venv) into another profile's shared setup.
        **({"profile": "unsloth-zoo"} if any(is_zoo(a.repo) for a in targets) else {}),
        # A repo-local probe / criteria (an --overlay, or files added to amd_ci/ by hand) no longer rules packing
        # out: push_queue carries the dir's extra amd_ci/ files into the pack and still proves the dir regenerates
        # byte for byte. Windows stays out: its template has no single-job batch (see compose()).
        "packable": bool(not args.windows and mode == "exclusive"),
        "targets": [{"label": a.label, "pr": a.pr, "repo": a.repo, "tests": list(a.tests), "probe": a.probe,
                     "criteria": a.criteria, "probe_args": a.probe_args, "merged": bool(a.merged),
                     **({"test_root": a.test_root} if a.test_root != default_test_root(a.repo) else {}),
                     "patch": f"amd_ci/patches/{a.patch.name}" if a.patch else None,
                     "patch_base": a.patch_base} for a in targets],
    }


def _rerun_target(out: Path, branch_arg: str | None) -> tuple[str, int]:
    """(branch, next attempt) for `--rerun` into `out`: only an earlier scaffold.py output qualifies, i.e. its
    amd_ci_batch.json manifest names a branch and .github/workflows holds exactly that branch's workflow."""
    mf = out / "amd_ci_batch.json"
    try:
        old = json.loads(mf.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        raise SystemExit(f"--rerun: {mf} is missing or unreadable, so {out} is not an earlier scaffold.py output; "
                         f"scaffold a new --out instead") from None
    branch = old.get("branch") if isinstance(old, dict) else None
    if not isinstance(branch, str) or not branch:
        raise SystemExit(f"--rerun: {mf} names no branch")
    if branch_arg and branch_arg != branch:
        raise SystemExit(f"--rerun reuses the branch {branch} of {out}; drop --branch {branch_arg} (or scaffold a new --out "
                         f"for a new branch)")
    wf = out / ".github" / "workflows"
    names = sorted(p.name for p in wf.iterdir()) if wf.is_dir() else []
    if names != [f"{branch}.yml"]:
        raise SystemExit(f"--rerun: {wf} holds {names or 'nothing'}, not just {branch}.yml; refusing to rewrite workflows "
                         f"this tool did not write")
    return branch, int(old.get("attempt") or 1) + 1



def patch_check_repos() -> list[Path]:
    """Local clones that may hold a --patch-base: AMD_CI_PATCH_CHECK_REPO (os.pathsep list), then
    $WORKSPACE/unsloth and this checkout's sibling unsloth clone."""
    out = [Path(x) for x in os.environ.get("AMD_CI_PATCH_CHECK_REPO", "").split(os.pathsep) if x]
    if os.environ.get("WORKSPACE"):
        out.append(Path(os.environ["WORKSPACE"]) / "unsloth")
    out.append(Path(__file__).resolve().parents[2] / "unsloth")
    return out


def patch_applies_locally(patch: Path, base: str, repos: list | None = None) -> tuple[str, str]:
    """("ok" | "fail" | "skip", detail): `git apply --cached --check` of the patch against `base`'s tree in a
    throwaway index of the first local clone that has the commit (no checkout, no change to that clone). The runner
    applies it with `git apply --index` at the same commit, so a "fail" here is the Resolve states failure of
    2026-12-09 (run 48351450713: "does not exist in index") caught before the push. "skip": no clone has `base`."""
    for repo in repos if repos is not None else patch_check_repos():
        if not (Path(repo) / ".git").exists():
            continue
        has = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{base}^{{commit}}"], capture_output = True)
        if has.returncode != 0:
            continue
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(td) / "index")}
            rt = subprocess.run(["git", "-C", str(repo), "read-tree", base], env = env, capture_output = True,
                                text = True)
            if rt.returncode != 0:
                return "skip", f"{repo}: read-tree failed: {rt.stderr.strip()[-200:]}"
            ap = subprocess.run(["git", "-C", str(repo), "apply", "--cached", "--check", str(Path(patch).resolve())],
                                env = env, capture_output = True, text = True, errors = "replace")
        if ap.returncode != 0:
            return "fail", f"{repo}\n{ap.stderr.strip()}"
        return "ok", str(repo)
    return "skip", "no local clone holds that commit (set AMD_CI_PATCH_CHECK_REPO to check before pushing)"

# ---------------------------------------------------------------- the Windows leg
# Sessions kept validating Windows-relevant PRs on the Linux leg only. A Linux scaffold of such a PR now also
# writes the Windows 11 branch (same gfx1151 boxes) beside it, unless --linux-only; every other scaffold names
# the Windows leg in its output, and the summary always says which OS legs exist and which do not.
WINDOWS_PATH = re.compile(r"\.(ps1|psm1|bat|cmd)$|(^|/|_)(win(dows|32)?|wsl|msvc)[/_.]", re.I)
WINDOWS_TEXT = re.compile(r"\b(windows|win32|wsl2?|powershell|winerror|msvc|visual studio|\.ps1)\b", re.I)
WINDOWS_CODE = re.compile(r"sys\.platform ?(==|!=|\.startswith\() ?['\"]win|os\.name ?(==|!=) ?['\"]nt['\"]|"
                          r"platform\.system\(\) ?(==|!=) ?['\"]Windows|IS_WINDOWS|_is_windows|\bWinError\b|"
                          r"CREATE_NO_WINDOW|\.exe['\"]|msvc|\$env:", re.I)


def _pr_topics():
    """pr_review/pr_topics.py of this tree (its windows topic is the shared definition), else None."""
    path = ROOT.parent / "pr_review" / "pr_topics.py"
    if not path.is_file():
        return None
    try:
        import importlib.util  # noqa: PLC0415
        spec = importlib.util.spec_from_file_location("pr_topics", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("pr_topics", mod)
        spec.loader.exec_module(mod)
        return mod
    except Exception:  # noqa: BLE001 - detection is advisory; the local regexes stand in
        return None


def windows_evidence(files: list[str], diff: str, title: str = "") -> list[str]:
    """Why a change looks Windows-relevant ([] = it does not). pr_topics' windows topic when importable."""
    pt = _pr_topics()
    if pt is not None and hasattr(pt, "classify"):
        try:
            return list(pt.classify(files, diff, title).get("windows", {}).get("evidence") or [])
        except Exception:  # noqa: BLE001
            pass
    ev = [f"path {f}" for f in files if WINDOWS_PATH.search(f)]
    if WINDOWS_TEXT.search(title or ""):
        ev.append(f"title: {title.strip()[:120]}")
    for line in (diff or "").splitlines():
        if line[:1] in "+-" and not line.startswith(("+++", "---")) and WINDOWS_CODE.search(line[1:]):
            ev.append(f"diff: {line[1:].strip()[:120]}")
            break
    return ev[:10]


def _patch_files(diff: str) -> list[str]:
    return re.findall(r"(?m)^\+\+\+ b/(\S+)", diff or "")


def target_pr_info(a) -> tuple[list[str], str, str] | str:
    """(files, diff, title) of one target, or why it is unknown. AMD_CI_SCAFFOLD_PR_INFO (a JSON file
    {"<pr>": {"files": [...], "diff": "...", "title": "..."}}) answers offline; a --patch is read locally;
    else `gh pr view` / `gh pr diff` through pr_topics.fetch."""
    info_file = os.environ.get("AMD_CI_SCAFFOLD_PR_INFO")
    if info_file:
        try:
            got = json.loads(Path(info_file).read_text(encoding = "utf-8")).get(str(a.pr))
        except (OSError, ValueError) as e:
            return f"AMD_CI_SCAFFOLD_PR_INFO unreadable ({e})"
        if got is None:
            return f"PR {a.pr} not in AMD_CI_SCAFFOLD_PR_INFO"
        return list(got.get("files") or []), got.get("diff") or "", got.get("title") or ""
    if a.patch:
        try:
            diff = Path(a.patch).read_text(encoding = "utf-8", errors = "replace")
        except OSError as e:
            return f"--patch unreadable ({e})"
        return _patch_files(diff), diff, ""
    if not a.pr:
        return "no PR number"
    pt = _pr_topics()
    if pt is None or not hasattr(pt, "fetch"):
        return "pr_review/pr_topics.py not in this tree"
    repo = re.sub(r"^https?://github\.com/|\.git$", "", str(a.repo)).strip("/")
    try:
        files, diff, title, _author = pt.fetch(a.pr, repo, timeout = 45)
    except Exception as e:  # noqa: BLE001 - no network, no gh: the leg is suggested instead
        return f"could not read PR {a.pr} ({str(e)[:120] or e.__class__.__name__})"
    return files, diff, title


def windows_relevance(targets: list) -> tuple[list[str], list[str]]:
    """(evidence, unknown reasons) over every target."""
    ev, unknown = [], []
    for a in targets:
        got = target_pr_info(a)
        if isinstance(got, str):
            unknown.append(got)
            continue
        ev += [f"PR {a.pr}: {e}" for e in windows_evidence(*got)]
    return ev, unknown


def windows_leg_args(args, branch: str):
    """The Linux args turned into the Windows leg's: --windows (Studio's install.ps1, or ROCm torch for the zoo),
    Linux-only flags dropped, <out>_win / <branch>-win."""
    w = copy.copy(args)
    w.windows, w.linux_only, w.rerun = True, True, False
    w.out = args.out.with_name(args.out.name + "_win")
    w.branch = branch + "-win"
    w.no_gpu = w.no_suites = w.shared_gpu = w.one_job = w.no_setup_check = w.no_studio = False
    w.spoof_devices = 0
    if is_zoo(args.repo):
        w.windows_rocm_torch, w.windows_studio = args.windows_rocm_torch or "torch torchvision", False
    elif not args.windows_rocm_torch and is_unsloth(args.repo):
        w.windows_studio = True      # Studio's own install.ps1: ROCm torch + unsloth, the Windows install path
    return w


def os_legs_line(linux: str | None, windows: str | None) -> str:
    """The one summary line every scaffold ends with: which OS legs exist and which do not."""
    return ("OS legs (both on the same gfx1151 boxes): Linux ROCm: " + (linux or "NOT scaffolded")
            + " | Windows 11: " + (windows or "NOT scaffolded"))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


def run(args) -> int:
    raw = load_targets(args)
    targets = [target_args(args, t, i) for i, t in enumerate(raw, 1)]
    labels = [a.label for a in targets]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"target labels must be unique, got {labels}")
    multi = len(targets) > 1
    branch = args.branch or (f"amd-ci-pr{targets[0].pr}" if not multi else
                             "amd-ci-batch-" + "-".join(str(a.pr) for a in targets)[:60])
    for a in targets:
        validate(a)
        bad = diffusion_state_only_problem(a)
        if bad:
            raise SystemExit(f"refusing: {bad}")
        if remote_checks_on():
            bad = tests_root_problem(a)
            if bad:
                raise SystemExit(f"refusing: {bad}. The workflow was not written.")
    if multi and len({is_zoo(a.repo) for a in targets}) > 1:
        raise SystemExit("unsloth-zoo targets install their own environment (ROCm torch venv, unsloth main); "
                         "scaffold them apart from unslothai/unsloth targets")
    if args.one_job and (args.windows or not args.shared_gpu):
        raise SystemExit("--one-job applies to Linux --shared-gpu batches (exclusive Linux batches are one job already)")
    if multi and (args.spoof_devices or args.spoof_nvidia) and args.windows:
        raise SystemExit("spoof flags with several Windows targets are not supported; scaffold them one by one")
    patches = [a.patch.name for a in targets if a.patch]
    if len(set(patches)) != len(patches):
        raise SystemExit(f"two targets carry a patch of the same file name {patches}; rename one")
    out = args.out
    attempt = 1
    if args.rerun:
        branch, attempt = _rerun_target(out, args.branch)

    # Scaffolding writes a workflow, so it must be impossible to aim it at an
    # existing repository's CI. Adding a workflow to a checkout that already has
    # them is the self-propagation shape the repo's semgrep rules exist to catch,
    # and this tool has no reason to do it: it builds a fresh throwaway branch
    # directory. Refuse anything else.
    existing = out / ".github" / "workflows"
    if args.rerun:
        pass   # _rerun_target() proved it is this toolkit's own output (one workflow named for its manifest's branch)
    elif existing.is_dir() and any(existing.iterdir()):
        raise SystemExit(
            f"refusing to scaffold into {shlex.quote(str(existing))}: it already contains workflows. "
            f"To rerun an earlier scaffold.py output on the same branch, add --rerun; otherwise point --out at "
            f"a new directory, e.g. --out {shlex.quote(str(out) + '_v2')}. This tool creates a throwaway CI branch, it does not add workflows to "
            f"an existing repo.")
    if not args.rerun and (out / ".git").exists() and (out / ".github" / "workflows").is_dir():
        raise SystemExit(f"refusing to scaffold into the existing git repo at {out}")

    for d in args.overlay:
        if not d.is_dir():
            raise SystemExit(f"--overlay {d}: not a directory")

    for a in targets:
        a.probe = toolkit_relative(a.probe, out, args.overlay)
        a.criteria = toolkit_relative(a.criteria, out, args.overlay)
    texts = [render(a, branch) for a in targets]
    text = compose(targets, texts, branch) if multi else texts[0]
    if args.diagnostic:
        text, n = re.subn(r"(?m)^env:\n", "env:\n  # scaffold.py --diagnostic: announce.py reports DIAGNOSTIC, never a regression verdict\n"
                          "  AMD_CI_DIAGNOSTIC: \"1\"\n", text, count = 1)
        if not n:
            text = text.replace("\njobs:\n", "\nenv:\n  AMD_CI_DIAGNOSTIC: \"1\"\n\njobs:\n", 1)
    if attempt > 1:
        text = re.sub(r'(?m)^name: "(.*)"$', lambda m: f'name: "{m.group(1)} (attempt {attempt})"', text, count = 1)

    out.mkdir(parents = True, exist_ok = True)

    # The toolkit has to travel with the branch: the runner checks out this
    # branch and nothing else.
    dest = out / "amd_ci"
    kept = refresh_toolkit(dest)
    if kept:
        print(f"kept {len(kept)} file(s) already in {dest} that the toolkit does not ship: "
              + ", ".join(kept[:8]) + (" ..." if len(kept) > 8 else ""))
    for d in args.overlay:
        shutil.copytree(d, dest, dirs_exist_ok = True, ignore = shutil.ignore_patterns("__pycache__", "*.pyc"))
    for a in targets:
        if a.patch:
            (dest / "patches").mkdir(exist_ok = True)
            shutil.copy(a.patch, dest / "patches" / a.patch.name)
    # The Windows runner's git converts LF to CRLF on checkout (core.autocrlf), which corrupts a
    # --patch (it no longer applies) and every byte compared against the PR's own files. The branch
    # is generated and holds nothing that wants CRLF, so it is checked out byte for byte everywhere.
    (out / ".gitattributes").write_text("* -text\n", encoding = "utf-8")
    for a in targets:
        if (out / a.probe).is_file():
            why = probe_argv_problem((out / a.probe).read_text(encoding = "utf-8", errors = "replace"),
                                     [t for t in shlex.split(differential_args(a)) if t != "--"])
            if why:
                raise SystemExit(f"{a.probe}: {why}. The workflow was not written.")
        for m in (a.probe, a.criteria):
            if not (out / m).is_file():
                print(f"note: {m} is not in {out} yet; add it (or pass --overlay) before pushing. "
                      f"push_queue.py refuses a branch whose workflow runs a file it does not carry.")

    wf_dir = out / ".github" / "workflows"
    wf_dir.mkdir(parents = True, exist_ok = True)
    wf = wf_dir / f"{branch}.yml"
    wf.write_text(text, encoding = "utf-8")
    (out / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding = "utf-8")
    mode = "exclusive" if re.search(r"(?m)^\s*group:\s*amd-ci-gfx1151-gpu(?:-windows)?\s*$", text) else "shared"
    (out / "amd_ci_batch.json").write_text(json.dumps(manifest(args, targets, branch, mode, attempt), indent = 1),
                                           encoding = "utf-8")

    print(f"wrote {wf}" + (f" ({len(targets)} targets: " + ", ".join(f"{a.label}=PR {a.pr}" for a in targets) + ")"
                           if multi else ""))
    rc = subprocess.run([sys.executable, str(ROOT / "lib" / "lint_workflow.py"), str(wf)]).returncode
    if rc != 0:
        print("\nlint found error-level problems; fix them before pushing")
        return rc

    what = f"PR {targets[0].pr}" if not multi else "PRs " + ", ".join(str(a.pr) for a in targets)
    legs = windows_leg(args, targets, branch) if not args.windows else None
    print(f"""
next (queued: waits its turn instead of evicting another branch's GPU job; --no-wait returns once queued,
without it submit blocks until the run ends, so start that in the background):
  python {ROOT / "push_queue.py"} submit --dir {out} --branch {branch} --no-wait

or push directly, skipping the queue:
  cd {out} && git init -q && git checkout -q -b {branch}
  git add -A && git commit -q -m "Validate {what} on gfx1151"
  git remote add ooba https://github.com/oobabooga/unsloth.git
  git push -q ooba HEAD:refs/heads/{branch}
""")
    if args.windows:
        print(os_legs_line("not in this branch (scaffold.py without --windows writes the Linux leg)",
                           f"{out} (branch {branch})"))
    else:
        print(os_legs_line(f"{out} (branch {branch})", legs))
    return 0


def windows_leg(args, targets: list, branch: str) -> str:
    """For a Linux scaffold: write the Windows leg beside it when the change looks Windows-relevant (and
    --linux-only was not passed), else say how to get it. Returns the Windows half of the OS-legs line."""
    w = windows_leg_args(args, branch)
    cmd = (f"scaffold.py ... --windows{' --windows-studio' if w.windows_studio else ''} --out {w.out} "
           f"--branch {w.branch}")
    if args.linux_only:
        return f"not scaffolded (--linux-only); for a Windows check: {cmd}"
    if args.rerun:
        return (f"{w.out} (branch {w.branch}), already scaffolded" if (w.out / ".github" / "workflows").is_dir()
                else f"not scaffolded (--rerun does not add it); for a Windows check: {cmd}")
    if os.environ.get("AMD_CI_SCAFFOLD_DETECT", "1") == "0":
        return f"not scaffolded (AMD_CI_SCAFFOLD_DETECT=0); available: {cmd}"
    if not all(is_pytest_probe(a.probe) for a in targets):
        print(f"Windows 11 leg available (same gfx1151 hardware): a custom probe is not ported on its own; if it runs on "
              f"Windows, {cmd}")
        return f"not scaffolded (custom probe); available: {cmd}"
    ev, unknown = windows_relevance(targets)
    if not ev:
        why = f"Windows relevance unknown: {'; '.join(unknown)}" if unknown else "no Windows-relevant change found"
        print(f"Windows 11 leg available (same gfx1151 hardware, the only real-GPU Windows check besides the remote "
              f"RTX 5090 box): {why}; for any Windows-relevant change add it with {cmd}")
        return f"not scaffolded ({why}); available: {cmd}"
    if (w.out / ".github" / "workflows").is_dir():
        return f"{w.out} (branch {w.branch}), already scaffolded"
    print(f"\nWindows-relevant change ({'; '.join(ev[:3])}{' ...' if len(ev) > 3 else ''}): scaffolding the Windows 11 "
          f"leg too (--linux-only opts out)")
    try:
        rc = run(w)
    except SystemExit as e:
        print(f"Windows leg NOT scaffolded: {e}. Scaffold it by hand: {cmd}")
        return f"NOT scaffolded ({str(e)[:100]}); by hand: {cmd}"
    if rc != 0:
        return f"scaffolded at {w.out} but its lint failed (rc {rc}); fix it before pushing"
    return f"{w.out} (branch {w.branch}), auto: Windows-relevant; submit it too"


if __name__ == "__main__":
    sys.exit(main())
