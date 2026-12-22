#!/usr/bin/env python3
"""Catch the workflow bugs that cost a real CI run, before spending one.

Every rule here corresponds to a run that was actually lost. They are cheap,
local, and none of them need a runner:

  E001  `rc=$?` in a step that never disables errexit. GitHub runs step shells
        as `bash -e`, so the failing command aborts the step and rc is never
        read. Fatal in any job whose subject is "does this fail".
  E002  `pkill -f <pattern>` where the pattern also matches the calling shell's
        own command line, so the step kills itself. Kill by recorded PID.
  E003  A heredoc terminator that is indented without `<<-`, so it never closes.
  E004  Parsing a probe's stdout as JSON. Importing an application module often
        prints a banner and corrupts it. Probes must write to a file.
  E005  `set -e`/pipefail plus a bare glob in a command substitution: a miss
        becomes a step failure.
  E006  A backgrounded payload inside `run_in_background`-style usage, or a
        trailing `&` on the work itself, which reports completion immediately.
  E007  A relative `amd_ci/...` path used after the step has `cd`'d elsewhere.
        The toolkit lives at $GITHUB_WORKSPACE; a state worktree does not
        contain it, so the command dies with ENOENT.
  W101  A GPU-measuring job without a concurrency group. Two GPU jobs can land
        on the same machine and move each other's numbers. Silent for a job that
        declares `AMD_CI_SHARED_GPU: "1"` (scaffold.py --shared-gpu): there the
        sharing is deliberate and capability.py reports `exclusive_gpu` as a gap.
  E108  A `--shared-gpu` job running a timing probe or criteria (perf / bench /
        timing). A co-tenant on the card moves the number being measured.
  W102  `--fail-under`-style skips: `exit 0` on a missing device, which reports
        "nothing to see" for "we did not get the hardware".
  E109  A job that builds its own venv and runs a probe with no torch provisioned
        before the first probe (no torch install, installer, constraints.py or a
        torch gate). The probe then dies on `import torch` or measures the CPU.
        Silent for a job declaring `AMD_CI_NO_TORCH: "1"` (no torch, by design).
  E110  A pip / uv install AFTER torch was installed in the job, with no pinned
        constraints (lib/constraints.py, PIP_CONSTRAINT / UV_CONSTRAINT, `-c`) and
        no `--no-deps`. Its resolver may replace the ROCm torch with PyPI's.
  E111  `strategy.matrix` on a job that joins a concurrency group. The group holds
        one runner plus one waiter, so the third leg evicts the second: the
        matrix cancels itself. Use scaffold.py --pr A,B,C (one exclusive batch job).
  W105  `gate.py --no-torch --require rocm|gpu`: those capabilities are read out of
        torch, so the gate can never pass; use `gate.py --host-only` before install.
  E113  A torch install (pip / uv install of torch, install.sh / install.ps1, host_cache.py torch-venv)
        in a job that has not run the preamble (or `host_cache.py root`) before it, or that points
        UV_CACHE_DIR / PIP_CACHE_DIR elsewhere or passes --no-cache-dir / UV_NO_CACHE. The runners wipe
        $HOME and $RUNNER_TEMP every job, so only the host cache root outlives it: without it each
        job downloads and unpacks ROCm torch again.
  W108  A pip / uv install of torch itself, not through `host_cache.py torch-venv`: it misses this
        machine's pre-built ROCm torch venv and pays the whole install every job.
  E112  A workflow for an unsloth-zoo PR (UPSTREAM names unsloth-zoo) that runs
        `install.sh` / `install.ps1`: the zoo has neither, so the step exits 127.
        scaffold.py --repo unslothai/unsloth-zoo provisions a ROCm torch venv instead.
  W107  A job of an unsloth-zoo workflow that runs a probe without
        `UNSLOTH_IS_PRESENT: "1"`: unsloth_zoo's import guard stops every probe.

The E10x family is the Windows AMD runners, which are a first-class target and
not a Linux runner with a different label. Every one of these was measured on
the four boxes, and every one of them fails the job before the first line of the
step runs, or worse, succeeds while measuring nothing:

  E100  A Windows job whose shell is not `powershell`. `pwsh` is not installed
        (PowerShell 5.1 Desktop only) and neither is `bash`. An UNSET shell is
        flagged too: the documented Actions default for Windows is `pwsh`, and
        these jobs only work by way of its fallback.
  E101  `docker` in a Windows job. Not installed on any of the four.
  E102  bash, `sh`, or a `.sh` script in a Windows job, `preamble.sh` above all.
        The Windows preamble is `lib/preamble.ps1`.
  W103  Branching on `$env:RUNNER_OS` in a Windows job. It has been observed
        blank on these runners, though it read correctly on the one measured
        most recently; see the rule text.
  E104  A bash-style `$RUNNER_TEMP` inside a PowerShell block. PowerShell reads
        that as an undefined variable and expands it to the empty string, so the
        step writes to the wrong place and still exits 0.
  E106  A self-hosted strix-halo selector with NO OS label (or an expression,
        `${{ matrix.os }}`, which hides the OS from this linter and push_queue). The pool now answers
        with both Linux and Windows machines, so such a job lands on whichever
        replies first and the workflow silently ran on the other OS.
  E107  A strix-halo selector carrying `ephemeral`, a label no runner has had
        since the pool became `devlab-dispatch`. The job never starts, sits
        `queued`, and holds the shared GPU group, so every run behind it is
        `pending` until someone cancels it.
  W104  `Out-File -Encoding utf8` into GITHUB_ENV from PowerShell 5.1, which
        writes a BOM (there is no utf8NoBOM before PowerShell 6). `Add-Content`
        does not.
  E114  A job whose `announce.py` reads a directory none of its `--out-dir` arguments writes
        (12-14: a generated workflow wrote out/gpu0..gpu3 while announce.py read out/gpu: 30 runs
        reached NO_REGRESSION and still failed on a missing VERDICT).
  W106  A Windows job that runs Python without `PYTHONUTF8: "1"` in its env. Python
        there writes cp1252 to a pipe, and one non-ASCII character printed by a
        probe or test is a UnicodeEncodeError (aw2-win1, 2026-12-06).

Usage:  python lint_workflow.py path/to/workflow.yml [...]
Exit 1 if any E-rule fires.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

Finding = tuple[str, str, str]  # (code, where, message)


def _default_shell(container: dict | None) -> str | None:
    """`defaults: {run: {shell: ...}}` at the workflow or job level."""
    if not isinstance(container, dict):
        return None
    run = (container.get("defaults") or {}).get("run") or {}
    return run.get("shell") if isinstance(run, dict) else None


def _runs_on_labels(job: dict) -> list[str]:
    ro = job.get("runs-on")
    if isinstance(ro, str):
        return [ro]
    if isinstance(ro, list):
        return [str(x) for x in ro]
    if isinstance(ro, dict):  # {group: ..., labels: [...]}
        labels = ro.get("labels") or []
        return [str(x) for x in (labels if isinstance(labels, list) else [labels])]
    return []


def is_windows_job(job: dict) -> bool:
    """True when the selector asks for a Windows runner.

    Label matching on the AMD pool is exact but case-insensitive, and the label
    the Windows boxes carry is `Windows`. `windows-latest` is here so the rules
    also fire on a hosted-runner job someone pasted in.
    """
    return any(l.lower() == "windows" or l.lower().startswith("windows-")
               for l in _runs_on_labels(job))


def _steps(doc: dict):
    wf_default = _default_shell(doc)
    for job_name, job in (doc.get("jobs") or {}).items():
        job_default = _default_shell(job) or wf_default
        for i, step in enumerate(job.get("steps") or []):
            if isinstance(step, dict) and "run" in step:
                label = step.get("name") or f"step[{i}]"
                shell = step.get("shell") or job_default
                yield job_name, job, f"{job_name}/{label}", step["run"], shell


def lint_text(where: str, body: str) -> list[Finding]:
    out: list[Finding] = []
    disables_errexit = re.search(r"^\s*set\s+\+e\b", body, re.M) is not None

    if re.search(r"^\s*rc=\$\?", body, re.M) and not disables_errexit:
        out.append(("E001", where,
                    "reads `rc=$?` but never runs `set +e`; GitHub's shell is `bash -e`, so a "
                    "non-zero exit aborts the step before rc is read"))

    for m in re.finditer(r"pkill\s+(-\w+\s+)*-f\s+[\"']?([^\"'\n]+)", body):
        pat = m.group(2).strip()
        out.append(("E002", where,
                    f"`pkill -f {pat}`: the pattern also matches the shell running it, so the "
                    f"step can kill itself. Record the PID and `kill \"$PID\"`"))

    for m in re.finditer(r"<<\s*(-?)\s*'?([A-Za-z_][A-Za-z0-9_]*)'?", body):
        dash, tag = m.group(1), m.group(2)
        if dash:
            continue
        # An unindented terminator must exist somewhere after the opener.
        rest = body[m.end():]
        if not re.search(rf"^{re.escape(tag)}\s*$", rest, re.M):
            if re.search(rf"^\s+{re.escape(tag)}\s*$", rest, re.M):
                out.append(("E003", where,
                            f"heredoc `{tag}` is closed by an INDENTED terminator without `<<-`, "
                            f"so it never closes"))

    if re.search(r"(python3?|jq)[^\n|]*\|\s*(python3?\b[^\n]*json\.load|jq\b)", body):
        out.append(("E004", where,
                    "pipes a program's stdout into a JSON parser; module import banners corrupt "
                    "it. Have the probe write JSON with `--out` and read the file"))

    if re.search(r"pipefail", body) and not disables_errexit:
        for m in re.finditer(r"\$\(\s*(ls|find|grep|pgrep)\s+[^)]*\)", body):
            frag = m.group(0)
            has_glob = "*" in frag
            piped = "|" in frag
            if not (has_glob or piped):
                continue
            # `2>/dev/null` hides the message, NOT the exit status, and under
            # pipefail the pipeline still inherits the failure. Only `|| true`
            # (or a conditional context) actually makes the miss survivable.
            # This exact shape cost a run: an ls over a not-yet-created path
            # returned 2 and failed the gate step.
            if "|| true" in frag or "||true" in frag:
                continue
            out.append(("E005", where,
                        f"`{frag[:60]}` can miss under `set -e` + `pipefail` and fail the step; "
                        f"`2>/dev/null` suppresses the message, not the exit status. "
                        f"Append `|| true`"))

    for line in body.splitlines():
        s = line.strip()
        if s.endswith("&") and not s.endswith("&&") and "nohup" in s:
            out.append(("E006", where,
                        "`nohup ... &` backgrounds the work out of the step's shell, so the step "
                        "exits before the work finishes"))

    # E007. The toolkit is only at the checkout root, so a relative reference to
    # it stops resolving the moment the step cd's into a state worktree. A `cd`
    # back to $GITHUB_WORKSPACE (or a bare `cd -`) restores it.
    cwd_moved = False
    for line in body.splitlines():
        s = line.strip()
        m = re.match(r"cd\s+(\S+)", s)
        if m:
            target = m.group(1).strip('"\'')
            cwd_moved = target not in ("-", "$GITHUB_WORKSPACE", "${GITHUB_WORKSPACE}")
            continue
        if not cwd_moved:
            continue
        for ref in re.findall(r"(?<![\w/$\"'])amd_ci/[\w/.\-]+\.(?:py|sh)", s):
            out.append(("E007", where,
                        f"`{ref}` is relative but this step has cd'd away from $GITHUB_WORKSPACE, "
                        f"so it resolves inside the worktree and does not exist; "
                        f'use "$GITHUB_WORKSPACE/{ref}"'))
    return out


# Env vars a step is likely to reach for. In bash `$RUNNER_TEMP`; in PowerShell
# the same text is an undefined variable that expands to "", which is why E104 is
# an error and not a style note.
GITHUB_ENV_NAMES = (
    "RUNNER_TEMP", "RUNNER_OS", "RUNNER_NAME", "GITHUB_ENV", "GITHUB_WORKSPACE",
    "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "GITHUB_PATH", "AMD_CI_WORK",
    "AMD_CI_PY", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
)


def lint_windows(where: str, body: str, shell: str | None) -> list[Finding]:
    """Rules for a step that runs on one of the Windows AMD runners."""
    out: list[Finding] = []

    if shell is None:
        out.append(("E100", where,
                    "no `shell:` on a Windows job. The documented Actions default for "
                    "Windows is `pwsh`, which is NOT installed on these runners; the job "
                    "only works via a fallback. Set `shell: powershell` explicitly"))
    elif shell.strip().lower() != "powershell":
        why = {
            "pwsh": "`pwsh: command not found`; there is no PowerShell 7 on these runners",
            "bash": "`bash: command not found`; one box has a WindowsApps bash.exe that is "
                    "the WSL stub, the others have none",
            "sh": "no POSIX shell on these runners",
        }.get(shell.strip().lower(), "not available on these runners")
        out.append(("E100", where,
                    f"`shell: {shell}` on a Windows job: {why}. The only working value is "
                    f"`shell: powershell` (PowerShell 5.1 Desktop)"))

    if re.search(r"(?<![\w.-])docker(?![\w.-])", body):
        out.append(("E101", where,
                    "runs `docker` in a Windows job. Measured on all four Windows AMD "
                    "runners: not installed (`docker : The term 'docker' is not "
                    "recognized`). Containerised work belongs on the Linux runners"))

    if re.search(r"preamble\.sh", body):
        out.append(("E102", where,
                    "sources `preamble.sh` in a Windows job. It is Linux only and refuses "
                    "to run under a Windows bash; use `lib/preamble.ps1`"))
    elif re.search(r"(?<![\w.-])(bash|sh)\s|\.sh(?![\w.])", body):
        out.append(("E102", where,
                    "invokes a POSIX shell or a `.sh` script in a Windows job; neither "
                    "`bash` nor `sh` is installed on these runners"))

    if re.search(r"RUNNER_OS", body):
        out.append(("W103", where,
                    "branches on `RUNNER_OS`. An earlier session recorded it EMPTY on four of "
                    "the Windows boxes; on DESKTOP-NILQUD2 (runner 2.337.0) it read 'Windows' "
                    "correctly. The likely explanation for the earlier reading is the E104 "
                    "trap, `${RUNNER_OS:-?}` being bash syntax inside a PowerShell block. "
                    "Either way it has been observed blank, so echo it before you trust it, "
                    "and prefer branching on the job over branching on the environment"))

    if (shell or "").strip().lower() != "bash":
        for name in GITHUB_ENV_NAMES:
            if re.search(rf"(?<!env:)\${{?{name}\b", body):
                out.append(("E104", where,
                            f"`${name}` is bash syntax. PowerShell reads it as an undefined "
                            f"variable and expands it to the empty string, so the step "
                            f"silently acts on the wrong path and still exits 0. "
                            f"Use `$env:{name}`"))

    if re.search(r"Out-File[^\n]*GITHUB_(ENV|OUTPUT|PATH)", body):
        out.append(("W104", where,
                    "writes GITHUB_ENV with `Out-File`. On PowerShell 5.1 `-Encoding utf8` "
                    "means utf8 WITH BOM (there is no utf8NoBOM before PowerShell 6) and the "
                    "BOM can corrupt the first name written. Use `Add-Content`"))
    return out


def lint_shell_syntax(where: str, body: str) -> list[Finding]:
    """`bash -n` on the block, with GitHub's expression syntax neutralised."""
    scrubbed = re.sub(r"\$\{\{[^}]*\}\}", "PLACEHOLDER", body)
    with tempfile.NamedTemporaryFile("w", suffix = ".sh", delete = False) as fh:
        fh.write(scrubbed)
        p = fh.name
    try:
        r = subprocess.run(["bash", "-n", p], capture_output = True, text = True)
        if r.returncode != 0:
            first = (r.stderr.strip().splitlines() or ["syntax error"])[0]
            return [("E000", where, f"bash syntax error: {first}")]
    finally:
        Path(p).unlink(missing_ok = True)
    return []


# Same timing pattern as scaffold.py's TIMING_MODULE, anchored to a probe / criteria path.
TIMING_REF = re.compile(r"(?:probes|criteria)/[\w.-]*(?:perf|bench|timing)[\w.-]*", re.I)


def _shared_gpu(job: dict) -> bool:
    return str((job.get("env") or {}).get("AMD_CI_SHARED_GPU", "")) == "1"


_PROBE_RUN = re.compile(r"differential\.py|amd_ci[/\\]probes[/\\]|amd_setup_check\.py")
_VENV_MAKE = re.compile(r"-m\s+venv\b|\buv\s+venv\b|\bvirtualenv\b")
_INSTALL = re.compile(r"(?P<manager>\buv\s+pip|-m\s+pip|\bpip3?)\s+install\b(?P<args>.*)", re.S)
_INSTALLER = re.compile(r"\binstall\.(?:sh|ps1)\b")
_TORCH_VENV = re.compile(r"\bhost_cache\.py['\"]?\s+torch-venv\b")
_CACHE_SETUP = re.compile(r"\bpreamble\.(?:sh|ps1)\b|\bhost_cache\.py['\"]?\s+root\b")
# A cache dir assigned anything but its own inherited value (`${UV_CACHE_DIR:-...}` keeps the host cache).
_CACHE_OVERRIDE = re.compile(r"(?:^|\s|:)((?:UV|PIP)_CACHE_DIR)\s*=\s*(?!['\"]?\$(?:\{\1\b|env:\1\b|\1\b))")
_NO_CACHE = re.compile(r"--no-cache(?:-dir)?\b|\bUV_NO_CACHE\s*=\s*['\"]?(?:1|true)|\bPIP_NO_CACHE_DIR\s*=")
_TORCH_WORD = re.compile(r"(?<![\w-])torch(?:\[[^\]]*\])?(?:[=<>~!]|\s|\"|'|$)")
_CONSTRAINT_KEYS = ("PIP_CONSTRAINT", "UV_CONSTRAINT")
_CONSTRAINED = re.compile(r"PIP_CONSTRAINT|UV_CONSTRAINT")
# The current shell's own constraint: `export PIP_CONSTRAINT=...` (bash) / `$env:PIP_CONSTRAINT = ...`.
_SHELL_CONSTRAINT = re.compile(r"^\s*(?:export\s+(?:\w+=\S+\s+)*|\$env:)((?:PIP|UV)_CONSTRAINT)\s*=")
# One shell token piece: a quoted string, an escaped char (bash \x, PowerShell `x), a comment, a separator, or a char.
_SHELL_PART = re.compile(r"""'(?:[^']|'')*'|"(?:[\\`].|[^"\\`])*"|[\\`].|(?<!\S)\#[^\n]*|&&|\|\||[;&|\n]|.""", re.S)


def shell_commands(body: str):
    r"""The simple commands of a run block, in order: continuations (bash `\`, PowerShell backtick) joined first,
    then split on `;`, `&&`, `||`, `|`, `&` and newlines outside quotes; comments dropped. Each install is then
    judged on its OWN flags, and an option on a continuation line stays with its command."""
    body = re.sub(r"[\\`]\r?\n[ \t]*", " ", body)
    parts: list[str] = []
    for m in _SHELL_PART.finditer(body):
        part = m.group()
        if part in (";", "&", "|", "&&", "||", "\n") or part.startswith("#"):
            if "".join(parts).strip():
                yield "".join(parts).strip()
            parts.clear()
        else:
            parts.append(part)
    if "".join(parts).strip():
        yield "".join(parts).strip()


_QUOTED = re.compile(r"'(?:[^']|'')*'" + r'|"(?:[\\`].|[^"\\`])*"')


class _Install:
    """An install found in a command: the installer, its args (quotes kept), and the full text."""

    def __init__(self, code: str, m: re.Match):
        self._code, self._m = code, m

    def group(self, name = 0) -> str:
        return self._code[self._m.start(name):self._m.end(name)] if name else self._code[self._m.start():self._m.end()]


def _find_install(code: str):
    """The install this command runs, never one named inside a quoted argument (`echo "x; pip install y"`): the
    installer is located with quoted strings blanked out, and its args are read back from the original text."""
    blank = _QUOTED.sub(lambda m: "Q" * len(m.group()), code)
    m = _INSTALL.search(blank)
    return _Install(code, m) if m else None


def _install_key(inst) -> str:
    """The constraint variable THIS installer reads: uv pip reads UV_CONSTRAINT only, pip reads PIP_CONSTRAINT only."""
    return "UV_CONSTRAINT" if inst.group("manager").split()[0] == "uv" else "PIP_CONSTRAINT"


def _keys(env: dict) -> set[str]:
    return {k for k in _CONSTRAINT_KEYS if k in {str(x) for x in env} and env.get(k) not in (None, "")}


def _torch_gate(line: str) -> bool:
    return "gate.py" in line and "--no-torch" not in line and "--host-only" not in line and \
        re.search(r"--require[^\n]*\b(rocm|gpu)\b", line) is not None


def _matrix_group_is_per_leg(job: dict, group) -> bool:
    """A matrix whose single axis renders a DISTINCT concurrency group per leg (`group: amd-${{ matrix.leg }}`,
    scalar values, no include): the legs never share a group, so E111's eviction cannot happen."""
    matrix = (job.get("strategy") or {}).get("matrix")
    if not isinstance(matrix, dict) or not isinstance(group, str) or matrix.get("include"):
        return False
    axis = re.fullmatch(r"[^${}]*\$\{\{\s*matrix\.([A-Za-z_]\w*)\s*\}\}[^${}]*", group)
    axes = {k: v for k, v in matrix.items() if k not in ("include", "exclude")}
    values = axes.get(axis.group(1)) if axis and len(axes) == 1 else None
    return isinstance(values, list) and bool(values) and all(isinstance(v, (str, int, float)) for v in values) \
        and len({str(v).casefold() for v in values}) == len(values)


def _job_group(job: dict):
    conc = job.get("concurrency")
    return conc.get("group") if isinstance(conc, dict) else conc


def _ancestors(jobs: dict, key: str) -> set[str]:
    pending, seen = [key], set()
    while pending:
        needs = (jobs.get(pending.pop()) or {}).get("needs") or []
        for dep in ([needs] if isinstance(needs, str) else needs):
            if dep in jobs and dep not in seen:
                seen.add(dep)
                pending.append(dep)
    return seen


def unordered_group_pairs(jobs: dict, group_of) -> list[tuple[str, str, str]]:
    """(group, a, b) for every two jobs in one reserved group with no `needs` path between them: the group holds one
    running job plus ONE pending, so while one runs the other waits as the pending slot, and any third arrival (another
    leg, another workflow) cancels it. A `needs` chain keeps the later job out of the group until the earlier ends."""
    by_group: dict[str, list[str]] = {}
    for key, job in jobs.items():
        if isinstance(job, dict):
            g = group_of(job)
            if g:
                by_group.setdefault(str(g).strip().lower(), []).append(key)
    out = []
    for g, keys in by_group.items():
        if len(keys) < 2:
            continue
        anc = {k: _ancestors(jobs, k) for k in keys}
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if a not in anc[b] and b not in anc[a]:
                    out.append((g, a, b))
    return out


def lint_setup(doc: dict) -> list[Finding]:
    """E109 / E110 / E111 / E113 / W105 / W108: the job-level setup order, read step by step, command by command."""
    out: list[Finding] = []
    wf_env = doc.get("env") or {}
    jobs = doc.get("jobs") or {}
    for group, a, b in unordered_group_pairs(jobs, lambda j: _job_group(j) if "${{" not in str(_job_group(j) or "")
                                                 else None):
        out.append(("E111", b, f"{a} and {b} share concurrency group `{group}` with no `needs` "
                               f"order between them: the group holds one runner plus one waiter, so one of them is "
                               f"cancelled. Chain them with `needs` or run them in one job (gpu_batch)"))
    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            continue
        group = _job_group(job)
        if (job.get("strategy") or {}).get("matrix") and group and not _matrix_group_is_per_leg(job, group):
            out.append(("E111", job_name,
                        f"strategy.matrix on a job in concurrency group `{group}`: the group holds one runner "
                        f"plus one waiter, so the third leg evicts the second and the matrix cancels itself. "
                        f"Run the targets serially in one job (scaffold.py --pr A,B,C emits gpu_batch)"))
        env = {**wf_env, **(job.get("env") or {})}
        no_torch = str(env.get("AMD_CI_NO_TORCH", "")) == "1"
        constrained = _keys(env)
        venv = torch = probed = False
        cached, cache_flagged = False, False
        for i, step in enumerate(job.get("steps") or []):
            if not isinstance(step, dict):
                continue
            where = f"{job_name}/{step.get('name') or f'step[{i}]'}"
            step_env = step.get("env") or {}
            env_override = [k for k in ("UV_CACHE_DIR", "PIP_CACHE_DIR") if k in step_env or k in (job.get("env") or {})
                            or k in wf_env]
            step_keys = constrained | _keys(step.get("env") or {})
            # A GITHUB_ENV write reaches the NEXT steps only; a step's env: and a shell export reach THIS step only.
            next_keys = set(constrained)
            for code in shell_commands(str(step.get("run") or "")):
                if "gate.py" in code and "--no-torch" in code and re.search(r"--require[^\n]*\b(rocm|gpu)\b", code):
                    out.append(("W105", where,
                                "`gate.py --no-torch --require rocm/gpu` can never pass (both are read out of "
                                "torch); use `gate.py --host-only --expect-arch gfx1151` before the install"))
                if _PROBE_RUN.search(code) and not probed:
                    probed = True
                    if venv and not torch and not no_torch:
                        out.append(("E109", where,
                                    "runs a probe in a venv this job built with no torch provisioned first (no "
                                    "torch install, installer, constraints.py or torch gate before it). Install "
                                    "ROCm torch (scaffold --windows-rocm-torch / --windows-studio) or declare "
                                    "`AMD_CI_NO_TORCH: \"1\"` on the job"))
                if _VENV_MAKE.search(code) or _TORCH_VENV.search(code):
                    venv = True
                if _CACHE_OVERRIDE.search(code) and not cache_flagged and cached:
                    # a later torch install in this step reads the overridden dir
                    env_override = env_override + [m.group(1) for m in _CACHE_OVERRIDE.finditer(code)]
                if re.search(r"\bconstraints\.py\b.*--github-env", code):
                    next_keys |= set(_CONSTRAINT_KEYS)          # constraints.py --github-env writes both
                elif re.search(r"(?:>>|Add-Content)[^\n]*GITHUB_ENV", code):
                    next_keys |= {k for k in _CONSTRAINT_KEYS if k in code}
                if _SHELL_CONSTRAINT.search(code):
                    # `export PIP_CONSTRAINT=a UV_CONSTRAINT=b` sets both; `$env:UV_CONSTRAINT = ...` sets one.
                    step_keys = step_keys | set(re.findall(r"(?:^|\s|:)((?:PIP|UV)_CONSTRAINT)\s*=", code))
                if _CACHE_SETUP.search(code):
                    cached = True
                inst = _find_install(code)
                torch_install = bool(inst and _TORCH_WORD.search(inst.group("args"))) or bool(_INSTALLER.search(code)) \
                    or bool(_TORCH_VENV.search(code))
                if torch_install and not cache_flagged:
                    why = None
                    if not cached:
                        why = ("before the preamble (or `host_cache.py root`) ran in this job, so no persistent cache "
                               "root is set")
                    elif env_override:
                        why = f"with {'/'.join(env_override)} set in a workflow / job / step env: block"
                    elif _NO_CACHE.search(code):
                        why = "with the cache turned off (--no-cache-dir / UV_NO_CACHE)"
                    if why:
                        cache_flagged = True
                        out.append(("E113", where,
                                    f"installs torch {why}. The runners wipe $HOME and $RUNNER_TEMP every job: only the "
                                    f"host cache root outlives it (lib/host_cache.py, run by lib/preamble.sh / "
                                    f"preamble.ps1), and without it every job downloads and unpacks ROCm torch again"))
                if inst and _TORCH_WORD.search(inst.group("args")) and not re.search(r"(?:^|\s)--dry-run\b", inst.group("args")):
                    out.append(("W108", where,
                                f"`{inst.group(0).strip()[:80]}` installs torch directly, missing this machine's "
                                f"pre-built ROCm torch venv: use `host_cache.py torch-venv` (scaffold's zoo / "
                                f"--windows-rocm-torch steps show the call)"))
                if inst:
                    args = inst.group("args")
                    # `-c FILE` / `--no-deps` count for THIS install only (and never `python -c` before it).
                    own = re.search(r"(?:^|\s)(?:-c|--constraint)(?:\s|=)", args) or \
                        re.search(r"(?:^|\s)--no-deps(?:\s|$)", args)
                    key = _install_key(inst)
                    if torch and key not in step_keys and not own:
                        out.append(("E110", where,
                                    f"`{inst.group(0).strip()[:80]}` after torch was installed, with no pinned "
                                    f"constraints for it ({key}): its resolver may swap the ROCm torch for PyPI's. "
                                    f"Run lib/constraints.py right after the torch install (exports PIP_CONSTRAINT "
                                    f"/ UV_CONSTRAINT) or pass -c / --no-deps"))
                if torch_install or _torch_gate(code) or "constraints.py" in code:
                    torch = True
            constrained = next_keys
    return out


def _is_zoo_upstream(env: dict) -> bool:
    return re.search(r"unsloth[-_]zoo(?:\.git)?/?$", str(env.get("UPSTREAM") or ""), re.I) is not None


def lint_profile(doc: dict) -> list[Finding]:
    """E112 / W107 (unsloth-zoo workflows) and W106 (Windows UTF-8 mode), per job."""
    out: list[Finding] = []
    wf_env = doc.get("env") or {}
    for job_name, job in (doc.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        env = {**wf_env, **(job.get("env") or {})}
        steps = [s for s in job.get("steps") or [] if isinstance(s, dict)]
        runs = [(f"{job_name}/{s.get('name') or f'step[{i}]'}", str(s.get("run") or ""), {**env, **(s.get("env") or {})})
                for i, s in enumerate(steps)]
        if _is_zoo_upstream(env):
            for where, body, _ in runs:
                if any(_INSTALLER.search(code) for code in shell_commands(body)):
                    out.append(("E112", where,
                                "runs install.sh / install.ps1 for an unsloth-zoo PR, which has neither (exit 127). "
                                "Scaffold with --repo unslothai/unsloth-zoo: a ROCm torch venv, unsloth main and the "
                                "zoo head"))
            probe = next((w for w, body, e in runs if _PROBE_RUN.search(body)
                          and str(e.get("UNSLOTH_IS_PRESENT", "")) != "1"), None)
            if probe:
                out.append(("W107", probe,
                            "runs a probe for an unsloth-zoo PR without `UNSLOTH_IS_PRESENT: \"1\"`; unsloth_zoo's "
                            "import guard stops it (`Please install Unsloth`)"))
        if is_windows_job(job):
            py = next((w for w, body, e in runs if re.search(r"\bpy(?:thon)?\b|AMD_CI_PY|\.py\b", body)
                       and str(e.get("PYTHONUTF8", "")) != "1"), None)
            if py:
                out.append(("W106", py,
                            "runs Python on Windows without `PYTHONUTF8: \"1\"` (and PYTHONIOENCODING utf-8) in the "
                            "env: output to a pipe is cp1252 there, and one non-ASCII character is a "
                            "UnicodeEncodeError"))
    return out


_CONT = re.compile(r"[\\`][ \t]*\r?\n")          # a bash `\` or PowerShell backtick line continuation
_OUT_DIR = re.compile(r"--out-dir[ \t=]+[\"']?([^\"'\s`]+)")
_ANNOUNCE = re.compile(r"announce\.py[\"']?[ \t]+[\"']?([^\"'\s`|;&]+)")


def _norm_dir(p: str) -> str:
    return p.replace("\\", "/").rstrip("/")


def lint_announce(doc: dict) -> list[Finding]:
    """E114: per job, every directory announce.py reads must be one an `--out-dir` of the same job writes."""
    out: list[Finding] = []
    for job_name, job in (doc.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        body = "\n".join(_CONT.sub(" ", str(st.get("run") or "")) for st in job.get("steps") or []
                         if isinstance(st, dict))
        dirs = {_norm_dir(m.group(1)) for m in _OUT_DIR.finditer(body)}
        if not dirs:
            continue
        for m in _ANNOUNCE.finditer(body):
            want = _norm_dir(m.group(1))
            if want not in dirs:
                out.append(("E114", job_name,
                            f"announce.py reads `{m.group(1)}` but no `--out-dir` of this job writes it "
                            f"(written: {', '.join(sorted(dirs))}); the run fails on a missing VERDICT whatever "
                            f"the arms found. Point announce.py at the arm's --out-dir (one call per arm)"))
    return out


def lint_workflow(path: Path) -> list[Finding]:
    doc = yaml.safe_load(path.read_text(encoding = "utf-8"))
    findings: list[Finding] = []
    gpu_jobs: set[str] = set()

    # E106 first: a selector with no OS label is now ambiguous, because the pool
    # answers with both Linux and Windows machines. Before the Windows boxes were
    # reachable this was merely redundant.
    for job_name, job in (doc.get("jobs") or {}).items():
        labels = [l.lower() for l in _runs_on_labels(job)]
        if any("${{" in label for label in labels) or "${{" in str(job.get("runs-on") or ""):
            findings.append(("E106", job_name,
                             "an expression in `runs-on` (e.g. `${{ matrix.os }}`) hides which OS the job "
                             "lands on, from this linter (Windows rules) and from push_queue (per-OS slots). "
                             "Write one job per OS with literal labels; scaffold.py --pr A,B,C does"))
        if "self-hosted" in labels and "strix-halo" in labels:
            if not any(l == "linux" or l == "windows" or l.startswith("windows-")
                       for l in labels):
                findings.append(("E106", job_name,
                                 "selects the strix-halo pool with no OS label. The pool "
                                 "answers with BOTH Linux and Windows machines, so this job "
                                 "lands on whichever replies first. Add `Linux` or `Windows`"))
            if "ephemeral" in labels:
                findings.append(("E107", job_name,
                                 "selects the strix-halo pool with the `ephemeral` label, which no "
                                 "runner carries; the job never starts and holds the shared GPU "
                                 "group. Use `devlab-dispatch`"))

    for job_name, job, where, body, shell in _steps(doc):
        windows = is_windows_job(job)
        if windows:
            # The bash rules are skipped rather than adapted: `rc=$?`, `pipefail`
            # and `bash -n` describe a shell this step will never run under, and a
            # linter that reports a bash syntax error for a PowerShell block gets
            # ignored wholesale. The rules that are about the JOB, not the shell
            # (W101, W102), still apply and are below.
            findings += lint_windows(where, body, shell)
        else:
            findings += lint_text(where, body)
            if (shell or "bash").strip().lower() in ("bash", "sh"):
                findings += lint_shell_syntax(where, body)
        if re.search(r"mem_get_info|memory_allocated|rocm-smi|nvidia-smi|torch\.cuda", body):
            env = {**(doc.get("env") or {}), **(job.get("env") or {})}
            masked = env.get("HIP_VISIBLE_DEVICES") == "" or \
                env.get("CUDA_VISIBLE_DEVICES") == ""
            if not masked:
                gpu_jobs.add(job_name)
        # Only when a hardware-absence test GUARDS the exit, not merely when the
        # words appear somewhere in a long block. A noisy warning gets ignored,
        # and this one is worth reading.
        lines = body.splitlines()
        for i, line in enumerate(lines):
            if not re.search(r"\bexit\s+0\b", line):
                continue
            window = " ".join(lines[max(0, i - 2):i + 1])
            absent = re.search(
                r"(no|not|missing|absent|cannot see|unavailable)\b[^\n]{0,40}"
                r"\b(gpu|device|cuda|hip|rocm|vulkan|torch)\b", window, re.I)
            guarded = re.search(r"(if\s|\|\||&&|then\b)", window)
            if absent and guarded:
                findings.append(("W102", where,
                                 "exits 0 when the hardware looks absent; a gate should FAIL, "
                                 "since a skip misreports missing hardware as nothing to see"))
                break

    for job_name, job in (doc.get("jobs") or {}).items():
        if not _shared_gpu(job):
            continue
        # A timing probe named in strategy.matrix (include values) reaches the steps as ${{ matrix.x }}.
        matrix = str((job.get("strategy") or {}).get("matrix") or "")
        for text in [matrix] + [str(step.get("run") or "") for step in job.get("steps") or []]:
            hit = TIMING_REF.search(text)
            if hit:
                findings.append(("E108", job_name,
                                 f"runs `{hit.group(0)}` with AMD_CI_SHARED_GPU=1. A shared card "
                                 f"may have a co-tenant that moves the number being measured; "
                                 f"drop --shared-gpu for timing work"))
                break

    findings += lint_setup(doc)
    findings += lint_profile(doc)
    findings += lint_announce(doc)

    for job_name in sorted(gpu_jobs):
        job = doc["jobs"][job_name]
        if not job.get("concurrency") and not _shared_gpu(job):
            findings.append(("W101", job_name,
                             "touches GPU memory but declares no concurrency group. The pool is "
                             "many machines, not one, so this is no longer a certainty; but two "
                             "GPU jobs can still land on the SAME machine, and then a co-tenant "
                             "moves the number being measured"))
    return findings


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print("usage: lint_workflow.py <workflow.yml> [...]")
        return 2
    total_err = 0
    for p in paths:
        findings = lint_workflow(p)
        print(f"== {p}")
        if not findings:
            print("   clean")
        for code, where, msg in findings:
            print(f"   {code} {where}: {msg}")
            if code.startswith("E"):
                total_err += 1
    print(f"\n{total_err} error-level finding(s)")
    return 1 if total_err else 0


if __name__ == "__main__":
    sys.exit(main())
