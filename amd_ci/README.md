# AMD CI

A reusable harness for validating changes on the AMD CI runners (Strix Halo
gfx1151). The pool has a Linux half (ROCm) and a Windows half (Windows 11, no
Docker); both are first-class targets here.

It exists because of a measured observation: across 19 CI runs, **zero** failed
because of the platform. All seven failures were harness authoring: an errexit
that swallowed an exit code, a `pkill -f` that matched its own shell, a detector
that read the wrong field, a glob that failed under `pipefail`. The runner is
reliable; writing correct one-off workflows is not. So this toolkit standardises
the plumbing and encodes each of those mistakes as a lint rule or a default.

## The one rule

> In differential mode, if the base state does not exhibit the defect, the
> verdict is **VOID**. Not a pass.

A green head leg with no demonstrated base failure shows only that the harness
ran. This is enforced in `lib/differential.py` and is deliberately not a
per-probe option: a reusable harness whose pass criteria are negotiable becomes
a green-tick generator, and then none of its results mean anything.

## Shape

A **probe** observes and never judges. A **criteria** module judges and never
observes. Keeping them apart is what stops a probe being written so it always
passes.

```
lib/preamble.sh       LINUX isolation: sudo shim, roots under $RUNNER_TEMP, set +e
lib/preamble.ps1      the WINDOWS counterpart, for `shell: powershell`
lib/gate.py           hardware gate; FAILS rather than skips
lib/capability.py     what this host can and cannot answer
lib/states.py         base / head / merge (or merge commit + parent) as worktrees
lib/differential.py   run probe per state, apply gates, decide, render
lib/lint_workflow.py  catch the bugs that cost real runs, before spending one
lib/announce.py       annotate the verdict; fail the job on a NON-result
lib/batch_summary.py  one verdict per target of a gpu_batch job; fails on a missing one
lib/amd_setup_check.py  ROCm torch + gfx1151 + bf16 matmul / LoRA step + unsloth, or exit 1
lib/constraints.py    pin the installed torch family (PIP_CONSTRAINT / UV_CONSTRAINT)
lib/cleanup.py        stop what the job left running under $AMD_CI_WORK (if: always())
probes/               pytest_probe.py, bf16_probe.py, plus your own
criteria/             pytest_no_regression.py, bf16_no_regression.py, plus your own
templates/workflow.yml, templates/workflow_windows.yml, scaffold.py, selftest.py
```

## Use

Most PRs need nothing written at all:

```bash
python amd_ci/scaffold.py --pr 9487 --out ci_pr9487 \
    --tests tests/test_sd_cpp_install.py
```

For a PR already merged, compare the merge commit to its parent:

```bash
python amd_ci/scaffold.py --pr 9315 --merged --out ci_pr9315 --no-gpu --tests tests/
```

Scaffolding lints the generated workflow and refuses to print the push command
while error-level findings remain.

`--tests` is relative to the test root (`--test-root`, the pytest probe's
`--subdir`): `studio/backend` for unslothai/unsloth, the checkout root for any
other `--repo`. A selection that exists only at the checkout root reads
`HARNESS: ... --test-root .` in the gate evidence (outcome HARNESS_ERROR). Only
the shipped `probes/pytest_probe.py` is handed `--tests`; scaffold refuses probe
args that a custom probe's strict `parse_args()` would reject, and a probe or
criteria named without `amd_ci/` (`criteria/x.py`) resolves to the branch's
`amd_ci/criteria/x.py`.

An unsloth-zoo PR: `--repo unslothai/unsloth-zoo`. The zoo has no `install.sh`,
so both jobs build a venv with ROCm torch from AMD's gfx1151 index (pinned at
once, pip.conf's extra index off for that pass), the zoo head's dependencies and
unsloth from main, and set `UNSLOTH_IS_PRESENT=1`; tests run from the checkout
root. On `--windows` it needs `--windows-rocm-torch SPEC`. Lint E112 flags an
`install.sh` in a zoo workflow, W107 a zoo probe without `UNSLOTH_IS_PRESENT`.

For anything the generic pytest probe cannot express, write a probe that emits
JSON and a criteria module with `MODE`, `gates()`, `table()` and either
`base_shows_defect`/`head_is_fixed` (differential) or `head_is_worse`
(regression). See `criteria/pytest_no_regression.py`.

Keep your probes and criteria in a directory of your own (`probes/`,
`criteria/`, `patches/` under it) and pass `--overlay DIR`: scaffold copies it
on top of the branch's `amd_ci/`. Scaffolding into an `--out` that already has
an `amd_ci/` refreshes the toolkit's own files and keeps every other file there
(it lists them); it never deletes a probe you added. Nothing in this repo
deletes a directory outside the `--out` you name, so a private toolkit copy
that a wrapper script rebuilds with `rmtree` (as a workspace-local
`amd1_scaffold_all.py` did on 2026-11-18) loses whatever was added by hand:
add it to that wrapper's overlay, not to the generated copy.

**Extra states.** An open PR also gets a `merge` state (the PR merged into
main). In differential mode it is judged by the criteria's optional
`state_is_fixed(name, obs)` when defined, else by `head_is_fixed`. A probe that
deliberately runs less at `merge` (no timing, no training) must either define
`state_is_fixed` to judge only what that state ran, or list the skipped parts
in the observation's `_skipped`. A `_skipped` state with no `state_is_fixed`
is not judged, and the run is then INCONCLUSIVE, never CONFIRMED: only
`state_is_fixed` can judge part of a state.
Judging a tests-only `merge` with the head's full rules read "no kernel
measurements" as FIX_INCOMPLETE.

### Several PRs or test sets in one workflow

```bash
python amd_ci/scaffold.py --pr 20795,20801 --probe bf16 --no-suites --out ci_b --branch amd-ci-batch-x
python amd_ci/scaffold.py --batch targets.json --out ci_b --branch amd-ci-batch-x   # [{"pr": N, "tests": [...], "probe": ..., "label": ...}, ...]
```

One verdict per target, from literal jobs, never a `strategy.matrix` (a matrix in the GPU group evicts
its own third leg, `${{ matrix.os }}` hides the OS from lint and the queue, a timing probe in
`matrix.include` escaped E108, and GitHub's ` (<values>)` job-name suffix escaped the queue):

- Linux exclusive (the default): ONE `gpu_batch` job takes `amd-ci-gfx1151-gpu` once, installs the
  environment once (from the first target's head; every probe still imports its own checkout), then
  runs each target's `Resolve states (tN, PR x)` and `Differential (tN, PR x)` serially into
  `out/tN/`, a failed target never stopping the next (`if: !cancelled()`), and a
  `Batch summary` step that fails the job when any target has no result. Its timeout is the
  per-target budget times the targets, up to 6 h.
- `--shared-gpu` and `--windows`: one job per target (`gpu_tN`, `windows_tN`), each with its own
  env, artifact and verdict; Windows keeps one `linux-control`.
- A target whose `Resolve states` fails is reported MISSING (its Differential is skipped, the others
  run); the shared install uses the first target that resolved; a failed shared setup skips every
  Differential (none measures on a broken environment) and the summary fails. Checkouts live under
  `targets/<label>/`, outside the uploaded `out/`.
- Every scaffold writes `amd_ci_batch.json` (targets + shared flags). By default (`submit --no-pack`
  opts a ticket out, `AMD_CI_QUEUE_AUTOPACK=0` turns it off host wide), `push_queue.py` folds waiting
  single-target exclusive Linux tickets of the same owner (user/workspace) with the same flags, remote
  and group (none `--long`, `--est-min` summing to at most the 150 min cap) into one `amd-ci-pack-<id>` branch of this shape when the group frees
  (`AMD_CI_QUEUE_PACK_MAX`, default 4). It packs only when every member's dir is byte-identical to
  what its manifest scaffolds to with this toolkit (an edited toolkit file means it is pushed on its own).
  Repo-local probes, criteria and helpers (an `--overlay`, or files added under `amd_ci/` by hand) are
  carried into the pack; two members with different bytes at one path are not packed together. Windows
  is not packable (its template has no single-job batch). `submit` prints `not packable: <reason>` for an
  exclusive ticket it cannot pack (`--long` already excludes a ticket: no need to add `--no-pack`). It pushes the
  pack before marking the members, and the members finish with the pack's run. Packed targets share
  the first target's installed dependencies.

### bf16 and the AMD setup

Every Linux GPU job runs `lib/amd_setup_check.py` after the install, on the BASE tree: a bf16 matmul
(dtype bf16, on the GPU, finite, within 2% of fp32), one tiny LoRA step in bf16 and fp32 from one seed
(finite, loss falls, bf16 loss / grads near fp32), and `unsloth.is_bfloat16_supported()` with unsloth
imported from that tree. It fails the job before any verdict is read (`--no-setup-check` drops it); a
transient hipBLAS / HIP runtime error (12-13: `HIPBLAS_STATUS_INVALID_VALUE` on Windows, passing 6 min
later) is retried once in a fresh process first.
`--probe bf16` makes the same observation a base-vs-head differential (`bf16_no_regression`, a
regression criteria whose base must pass every check: both broken alike is INCONCLUSIVE). Windows:
`--windows-studio` builds the venv with the head tree's `install.ps1` (ROCm torch + unsloth out of the
box, ~3 min) and runs the setup check with unsloth required; `--windows-rocm-torch SPEC` installs
torch only (unsloth optional; pass `--probe-args "--unsloth skip"` to the bf16 probe).

The setup itself: the pre-install gate is `gate.py --host-only` (/dev/kfd + KFD `gfx_target_version`;
the old `--no-torch --require rocm gpu` could never pass and was swallowed); `install.sh --local`
runs with a sandbox `HOME` (it writes a PATH line into `~/.bashrc`) under `lib/phase_time.py`: its
whole log in `out/install.log` (each line stamped with seconds since the start) and `phase: install.sh ...`
lines in the step log (total, uv's own `Resolved / Prepared / Installed ... in Xs`, the slowest stretches); the suites job masks the GPU on the Differential step only (masking
the install made `install.sh` pick the CPU torch); `lib/constraints.py` pins the torch family right
after the install, so a later `pip install` cannot swap the ROCm wheels (lint E110);
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` is set on GPU jobs; leftovers are killed in an
`if: always()` step.

**Each state imports its own tree.** `install.sh --local` installs the HEAD worktree editable into
the venv, so a base-arm probe used to import the head's unsloth and read NO_REGRESSION for a change it
never compared. `differential.py` now puts the state's checkout first on `PYTHONPATH`, records where
package was really imported from, inside every Python process the probe runs (`lib/audit_site/`
sitecustomize hook, `_import_origins`), for the top-level packages of ALL states. The run is
INCONCLUSIVE when a package came from another state's tree, a package this state ships came from
elsewhere, a package only another state ships was imported at all, or no audit record was written. The
hook writes at startup, at every watched import (so `os._exit` and forked workers leave evidence) and at
exit; the probe's own record is required. A child that rebuilds PYTHONPATH must put `$AMD_CI_AUDIT_SITE`
back in front (diffusion_bench's Studio shim does); one that drops it is not seen.

### A fix that is not a PR yet: `--patch`

```bash
git -C unsloth diff --binary <base> <fix> > fix.diff
python amd_ci/scaffold.py --pr 9487 --out ci_fix --patch fix.diff --patch-base <full base sha>
python amd_ci/scaffold.py --pr 9487 --out ci_fixw --windows --patch fix.diff --patch-base <full base sha>
```

base = `--patch-base`, head = base plus the diff, on Linux and Windows alike.
scaffold checks the diff applies before writing anything: in a local clone holding the base
(`AMD_CI_PATCH_CHECK_REPO`, `$WORKSPACE/unsloth`), else against the touched files fetched from GitHub's
raw host at the base (`AMD_CI_SCAFFOLD_REMOTE_CHECK=0` turns the remote checks off). The same pre-push pass
refuses pytest `--tests` files missing under `--test-root` at the PR head but present at another root, and
the diffusion probe's base-only `--state-only` narrowing (which can only end INCONCLUSIVE).
The branch carries `.gitattributes` `* -text`, so Git for Windows (installer
default `core.autocrlf=true`) checks the diff and the probes out byte for byte;
`states.py` clones the PR with `core.autocrlf=false` so its files match the
Linux leg's bytes; the scaffold records the diff's sha256 and `states.py`
refuses a different diff (one whose only change is CRLF is restored to LF).
A probe comparing bytes it did not check out itself uses `lib/eol.py`
(`sha256_lf`, `same_text`).

### Pushing

`push_queue.py submit` stages the directory as it is (`git add -A`) on every
push, so edits made after an earlier submit go out. A directory with nothing
to test (no `.github/workflows/*.yml`, or a probe / criteria / patch the
workflow names but the commit lacks) is refused at submit and at push and ends
as `push_refused`; it is never pushed as an empty commit.

### Fixtures

When the condition being measured has to hold across *every* state's probe, use
a fixture. The motivating case is "another process is holding VRAM": that must
be equally true for the base and head readings or they are not comparable, and
a per-state probe cannot arrange it.

```bash
python amd_ci/lib/differential.py \
  --states .../states.json \
  --probe amd_ci/probes/gpu_summary_probe.py \
  --criteria amd_ci/criteria/gpu_summary_sees_others.py \
  --fixture amd_ci/probes/vram_holder_fixture.py \
  --fixture-arg=--gib --fixture-arg=4 \
  --out-dir out/
```

A fixture prints one JSON line containing `"status": "READY"` when it is up;
the runner polls for that rather than sleeping. It is stopped by PID, never by
`pkill -f`. If it never becomes ready the verdict is **INCONCLUSIVE**, because a
differential measured against a condition that was never established is no
result rather than a failing one.

Its READY payload lands in the observations as `_fixture`, which criteria read
for non-vacuity gates (for example "the holder really held >= 2 GiB").

## Lint rules, and the run each one cost

| code | catches |
|---|---|
| E000 | `bash -n` syntax error in a `run:` block |
| E001 | `rc=$?` with no `set +e`; GitHub's shell is `bash -e`, so the step aborts first |
| E002 | `pkill -f` whose pattern matches the calling shell, so the step kills itself |
| E003 | heredoc closed by an indented terminator without `<<-` |
| E004 | parsing a program's stdout as JSON; import banners corrupt it |
| E005 | glob or pipeline under `pipefail`; `2>/dev/null` hides the message, not the status |
| E006 | `nohup ... &` backgrounding the work out of the step's shell |
| E007 | a relative `amd_ci/...` path in a step that has `cd`'d away from the checkout |
| W101 | a GPU-measuring job with no concurrency group (silent for a `--shared-gpu` job) |
| E108 | a `--shared-gpu` job running a timing probe or criteria (`perf` / `bench` / `timing`) |
| W102 | `exit 0` when hardware is absent, which misreports a miss as nothing to see |
| E100 | a Windows job whose shell is not `powershell`, including an unset one |
| E101 | `docker` in a Windows job; it is not installed on any of them |
| E102 | bash, `sh` or a `.sh` script in a Windows job |
| W103 | branching on `RUNNER_OS` in a Windows job; it has been observed blank |
| E104 | a bash-style `$RUNNER_TEMP` in a PowerShell block, which expands to `""` |
| E106 | a `strix-halo` selector with no OS label, now that both OSes answer |
| E107 | a `strix-halo` selector carrying `ephemeral`, a label no runner has; the job never starts and holds the GPU group |
| E114 | `announce.py` reads a directory no `--out-dir` of its job writes; the run fails on a missing VERDICT whatever the arms found. `submit` also refuses it, and a diffusion `--state-only` base narrower than the head, for hand-written or generated workflows that skip scaffold.py |
| W104 | `Out-File` into `GITHUB_ENV` from PowerShell 5.1, which writes a BOM |
| E106 | also an expression in `runs-on` (`${{ matrix.os }}`), which hides the OS from lint and the queue |
| E108 | also a timing probe named in `strategy.matrix` (`include` values) |
| E109 | a probe run in a venv the job built with no torch provisioned first (a custom probe venv died on `import torch`); silent with `AMD_CI_NO_TORCH: "1"` |
| E110 | a pip / uv install after torch with no pinned constraints or `--no-deps` (its resolver can swap the ROCm torch) |
| E111 | `strategy.matrix` on a job in a concurrency group: the third leg evicts the second |
| W105 | `gate.py --no-torch --require rocm/gpu`, which can never pass; use `--host-only` |
| W106 | a Windows job running Python without `PYTHONUTF8: "1"` (cp1252 to a pipe: `UnicodeEncodeError`) |
| E112 | `install.sh` / `install.ps1` in an unsloth-zoo workflow (the zoo has neither: exit 127) |
| W107 | an unsloth-zoo probe without `UNSLOTH_IS_PRESENT: "1"` (the zoo's import guard stops it) |

Verified against git history: E001 fires on the two revisions whose runs it cost,
E005 on the revision whose run it cost. The E10x family is verified against the
runners themselves; see "Windows" below.

The bash rules are skipped on a Windows job rather than adapted. `rc=$?`,
`pipefail` and `bash -n` describe a shell the step will never run under, and a
linter that reports an unfixable bash syntax error for a PowerShell block gets
ignored wholesale. W101 and W102 are about the job, not the shell, so they still
apply on both.

## What the hardware can and cannot answer

`lib/capability.py` holds this, and every report auto-appends a "Not tested here"
section from it. Do not hand-write that section and do not omit it: on a Linux
runner NVIDIA UUID masks, MIG, multi-GPU, XPU, MLX and Windows are all
unreachable, and a report that stays silent about them overstates its reach.

`windows` is a gap for the JOB, not for the pool. The Windows runners are
reachable (see below), so the gap now says which selector reaches them rather
than claiming the pool is Linux. `windows_docker` is a separate capability
precisely so this stays honest in both directions: one combined gap would either
report a Windows-only change as unreachable when it is not, or report a
containerised one as reachable when it is not. Both are computed from an observed
profile, never asserted.

**The gaps are computed, but `NEEDS` is authored.** `untested_section` renders
`NEEDS` minus what the host has, so an under-declared `NEEDS` yields no gaps.
A Windows-only PR whose criteria declared only `["rocm"]` produced a report with
no bounds at all. So the section is now rendered even when nothing is missing,
saying explicitly that it is a claim about the declaration, and `differential.py`
emits a `::warning::` for that case. Writing a criteria module still means
listing every capability the change touches, not only the ones the host has.

This is the part that does **not** generalise. The harness runs anywhere; the
*claims* of any one run are bounded by the machine that ran it, which is one
integrated GPU, on Linux under RADV, or one Windows box with no Docker.

### Multi-GPU wiring, on a one-GPU box

`multi_gpu` used to be a permanent gap. It is not, for one class of question.
`scaffold.py --spoof-devices N` preloads `lib/device_multiplier.py`, an LD_PRELOAD
shim over the HIP runtime reporting N extra devices and folding the extra ordinals
onto the real one. Measured here: `torch.cuda.device_count()` is 2, `cuda:1` accepts
real tensors, and a real matmul runs on it. Selection logic, arch gates and code
assuming a single device all become reachable.

The phantom device is the real GPU wearing another number, so sharding, throughput,
collectives and mixed architectures get a **confident wrong answer** rather than an
error. Activation and disclosure are therefore one action: the flag sets
`AMD_CI_SPOOFED_DEVICES`, `capability.py` subtracts the fabricated devices, and
`multi_gpu` stays UNMET with an explicit note. `selftest.py` mutation-checks that.

It only fools HIP: amd-smi, sysfs and KFD still report one GPU, so code enumerating
through amd-smi (including Studio's `utils/hardware/hardware.py`) needs its own stub.
And symbol coverage is only what torch drives; an unwrapped ordinal-taking HIP call
dies with `hipErrorInvalidDevice` 101, as the first version did inside rocBLAS.

### NVIDIA identity on AMD

Unsloth and Studio branch on the vendor early: `torch.version.hip` / `.cuda`, the
device name, the compute capability, `nvidia-smi` output. On this pool all of that
says AMD, so the NVIDIA branches are unreachable, and on Windows those are the
branches nearly every user takes. `scaffold.py --spoof-nvidia` (Linux and
`--windows`) adds a step, after the gate and before Differential, running
`lib/nvidia_identity.py`, which builds a directory put on PYTHONPATH and PATH:

- `sitecustomize.py` hooks `import torch`: `torch.version.hip = None`,
  `torch.version.cuda = 12.8`, and `get_device_name` / `get_device_capability` /
  `get_device_properties` report an RTX 4090 at sm_89 (every other property read from
  the real device). `is_available`, `device_count` and the tensors stay real. A
  pre-existing `sitecustomize` further down the path still runs.
- `nvidia-smi` (sh) and `nvidia-smi.cmd` / `.bat` answer `-L`,
  `--query-gpu=<fields> --format=csv[,noheader][,nounits]` for the fields code parses
  (index, name, uuid, memory.total/used/free, utilization.gpu, driver_version,
  compute_cap, pci.bus_id) and a bare table. Any other flag or field exits 2 naming
  it, so an unhandled call fails visibly rather than parsing as an empty answer.

Reachable: vendor detection, `nvidia-smi` parsing, capability gates (sm_80+ paths),
install branch selection, the Windows + NVIDIA code path up to the first real CUDA
call. NOT reachable: NVIDIA kernels, CUDA-only wheels (bitsandbytes CUDA build,
flash-attn, xformers, vLLM CUDA), NVML, performance. Past the vendor check the code
runs HIP underneath or fails, which is itself the answer for "does this path assume
real CUDA". torch internals see the spoof too (inductor, `cpp_extension`), so
`torch.compile` under it is not evidence about either vendor.

Activation sets `AMD_CI_SPOOFED_VENDOR=nvidia`; `capability.py` reads the real
vendor from the originals the hook stashes (`torch.version._amd_ci_real_hip`,
`torch.cuda._amd_ci_real_get_device_properties`), keeps `nvidia` UNMET and names the
fabrication in "Not tested here". `selftest.py` mutation-checks that.

Windows limit: `CreateProcess` appends only `.exe`, so `subprocess.run(["nvidia-smi"])`
without `shell=True` does not find the `.cmd` shim; `shutil.which("nvidia-smi")`
(PATHEXT) and `shell=True` do. Code that resolves the path first is reached.

## Windows

The pool's Windows half is reachable and does not queue:

```bash
python amd_ci/scaffold.py --pr 9487 --windows --out ci_pr9487w \
    --tests tests/test_sd_cpp_install.py
```

That emits `runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]` with
`shell: powershell`, `lib/preamble.ps1`, and a `linux-control` job that differs
from it only in the OS label.

The Windows half is 16 boxes, runner names `ephemeral-devlab-x2-la03-s02-d01..d08-<id>` and
`...-s05-d01..d08-<id>` (14-day audit to 2026-12-04; older runs named them `X2-LA01-*` and
`DESKTOP-*`). The earlier measurements below were taken on five of them, all alike:

- Windows 11 Pro 10.0.26200 build 26200, 64-bit; GMKtec NucBox EVO-X2, 32 logical
  processors, 68,340,748,288 bytes RAM, ~1.75 TB free on C:.
- `AMD Radeon(TM) 8060S Graphics` visible to Windows, driver `32.0.22018.5`,
  device `0x1586`, status OK.
- Present: `wsl.exe`, `git.exe`, `C:\Program Files\Python312\python.exe`,
  `amd-smi.exe` in `system32`.

The shell traps, each of which fails before the step's first line runs:

- `shell: pwsh` gives `pwsh: command not found`. **There is no PowerShell 7**, only
  PowerShell 5.1.26100.9168 Desktop edition. The documented Actions default for
  Windows is `pwsh`, so these jobs work only through its fallback: say
  `shell: powershell` explicitly.
- `shell: bash` gives `bash: command not found`. One box has a WindowsApps
  `bash.exe` execution alias which is the WSL stub; the others have nothing.
  `preamble.sh` refuses under both rather than putting the work root somewhere the
  job cannot see.
- `$env:RUNNER_OS` was recorded EMPTY on four of the boxes in an earlier session,
  but read `Windows` correctly on `DESKTOP-NILQUD2` under runner 2.337.0. The
  likely explanation for the blank is the E104 trap itself: `${RUNNER_OS:-?}` is
  bash syntax, and inside a PowerShell block it expands to the empty string
  regardless of the environment. Treat it as suspect (W103), echo it before you
  branch on it, and prefer branching on the job.
- The `x2-la03-s02-*` name stems are SHARED with the Linux pool, so the name does
  not tell you which OS answered either.

**`docker` is not installed on any of them** (`docker : The term 'docker' is not
recognized`), so Windows here is a target for non-Docker workloads only.
`capability.py` keeps `windows_docker` as a gap for exactly that reason.

`--spoof-devices` is refused with `--windows`: the device multiplier is an
LD_PRELOAD shim over the HIP runtime and has no Windows equivalent, so multi-GPU
wiring stays unreachable there.

### It has been run end to end

A `--windows --merged` scaffold for PR 10289, pushed to the fork, matched
`DESKTOP-NILQUD2` within seconds and ran the whole path: `preamble.ps1`, the host
gate (`windows: true`, `docker: false`, `windows_docker: false`, `amd_smi: true`),
`states.py` resolving both worktrees with Git for Windows, a venv, `differential.py`
probing base and head, `announce.py`, artifact upload. Total 2m04s.

It ended **INCONCLUSIVE**, and the job went red, which is the toolkit working: the
Studio backend suite collects 25 tests and skips all 25 on Windows, so there was no
comparison to make. A harness that reported that as a pass would be the failure.

### Telling "no matching runner" from "busy pool"

A label matching no runner does not fail the job, it queues it forever, and from
the run list that is indistinguishable from a full pool. The diagnosis is to run
the same workflow twice differing only in the OS label. `--windows` ships that as
a `linux-control` job in the same workflow, so one push answers it: if the control
leg starts and the Windows leg does not, the selector is wrong; if both stall, the
pool is busy. It dispatched in parallel every time it was tried.

## A green tick is not a result

Both Differential steps deliberately survive an unwelcome finding, so job status
reports the plumbing. A run that selects zero tests and returns INCONCLUSIVE in
90 seconds used to show a tick. `lib/announce.py` now closes each Differential
step: it annotates the verdict, and **fails the job on VOID or INCONCLUSIVE**,
which are non-results and belong with a failed hardware gate. Real findings
(CONFIRMED, FIX_INCOMPLETE, NO_REGRESSION) keep the job green. Read the verdict
from the artifact regardless.

## Runner facts worth knowing

- **The pool is MANY machines, not one.** A 14-day audit (to 2026-12-04, 1,450 runs)
  saw **28 Linux** runners (`x2-la03` s01 d01-d08, s02 d01-d04, s03 d01-d08, s04
  d01-d08) and **16 Windows** runners (s02 d01-d08, s05 d01-d08), one job each,
  names `ephemeral-devlab-x2-la03-sNN-dNN-<job id>`. Peak use was 9 GPU-measurement
  jobs at once (22 jobs of any kind); the exclusive group, not the pool, is the
  bottleneck: median 248 s and p90 52 min of waiting for it.
- **Consequence, and it is the expensive one: jobs share NO local state.** No
  Docker image cache, no pip cache, no disk. **A workflow that pulls an image in
  job A and uses it in job B is wrong**, and it does not fail loudly, it silently
  re-pulls. That exact assumption cost a re-pull of a 14 GB image.
- Two jobs may still land on the *same* machine, so a GPU measurement still needs
  the shared concurrency group. Nothing in the label set can pin or exclude a
  machine, so "two GPU jobs never run at once" is the only enforceable form of
  "no co-tenant moved my number".
- **The group starves waiters under contention.** It holds one runner plus one
  waiter and a third arrival cancels the waiter, so with several sessions pushing
  a queued job can be evicted run after run without ever starting. For a
  correctness probe (decisions, dtypes, losses, crashes) scaffold with
  `--shared-gpu`: the gpu job drops the group and starts on the next free runner,
  `AMD_CI_SHARED_GPU=1` makes `exclusive_gpu` UNMET so the verdict says the card
  may have had a co-tenant, and timing probes / criteria are refused (E108).
  Timing work keeps the exclusive group.
- **Push through the queue: `python amd_ci/push_queue.py submit --dir D --branch B`.**
  One host-wide FIFO (gpu_queue's shared lock dir) for every session: per GPU group
  (`amd-ci-gfx1151-gpu`, `amd-ci-gfx1151-gpu-windows`) at most one of this host's
  exclusive tickets waits at a time, the next is pushed once EVERY GPU-group job of it
  has started (not just the run: the suites job starts at once, and a chained
  `t0_trial -> m1_cells` still has to queue its second job); waiting single-target
  exclusive tickets are packed into one `gpu_batch` branch while their lane minutes (the measured
  median of their kind, once it has 3 holds, else `--est-min`) fit the long cap; `--shared-gpu` / Windows /
  suites-only branches are capped in runner JOBS per OS, Linux 24 and Windows 14
  (`AMD_CI_QUEUE_MAX_SHARED_LINUX` / `_WINDOWS`, or `AMD_CI_QUEUE_MAX_SHARED` for both; the
  `linux-control` job of a Windows branch is not counted), owners (`user/workspace_N`) taking turns,
  oldest ticket first within one; while others wait for the same OS, one owner holds at most half of its cap;
  a GPU job cancelled before any of its steps ran is requeued at the front, even while
  the suites job still runs. A failed push frees its slot at once and ends as
  `push_failed` after 3 tries or a deleted dir. `status` lists tickets (and a waiting ticket's last push
  error, dropped once a push succeeds); `cancel <id|branch> [--force]` withdraws your own ticket
  and cancels its run. A run that does not exist yet, or a cancel GitHub refuses (rate limit),
  becomes a cancel-pending marker that every tick retries until the run is cancelled or finished
  (`status` lists them; given up after `AMD_CI_QUEUE_CANCEL_PENDING_H`, default 6 h).
  Long exclusive runs: one exclusive run holds the GPU lane for every session (2026-12-10: 4-5 h custom
  llama.cpp sweeps put the Linux lane's p90 wait at 111 min). A hand-written workflow (no scaffold.py
  manifest) is judged on its GPU jobs' `timeout-minutes` (360 when unset), any branch on `--est-min M`;
  over `AMD_CI_QUEUE_EXCLUSIVE_LONG_MIN` (150) `submit` refuses it unless you split it, pass a real
  `--est-min`, or pass `--long`. A `--long` ticket waits behind the short ones until it has waited
  `AMD_CI_QUEUE_LONG_DEFER_MIN` (240), and a long ticket (`--long`, or an estimate over
  `AMD_CI_QUEUE_PENDING_MAX_MIN`, default the 150 min cap) is pushed only while the group's GPU is free:
  it never sits in GitHub's one pending slot behind a running GPU job, so a short ticket that arrives
  meanwhile goes first (12-12: a 5 min ticket waited 108 min behind a pending 4 h one). Past the defer
  time a waiting long head keeps the slot empty instead, so it is not starved. A ticket estimated at
  `AMD_CI_QUEUE_SHORT_MIN` (30) or less goes ahead of the others (round robin kept inside each class),
  except while such a long head waits. Measured GPU holds are kept per (unix user, kind, OS) for a
  scaffold.py branch (its manifest's probe family + criteria + probe `--mode`; older per-workspace keys
  still count), and per (unix user, branch family, OS) for a hand-written workflow: the branch with digits (PR numbers,
  rounds, timestamps) and `-rc` / `-vN` / `-retry` dropped, so `amd-ci-r10-lvk` and `amd-ci-r11-lvk-rc`
  share one history. With 3 holds of a key, `submit` without `--est-min` plans the lane on their median
  (`est_src: measured`; over the long cap it is queued as long, not refused); with no history
  `submit` warns from the owner's own median hold/estimate ratio. The warning is also kept on the
  ticket (`est_warning`). `scaffold_diffusion.py --plan` prints each part's `--est-min`.
  `submit --no-wait` returns right after the ticket is queued (position printed) and leaves a
  detached `wait <id> --until pushed` driver ticking (its log in the queue dir's `drivers/`, else
  `~/.cache/amd_ci_queue_drivers/`; when none can start, submit says the ticket is NOT pushed until you
  run `wait <id>`: other users' ticks cannot read a 0700 home); a plain `submit` (or `wait <id>`) blocks
  until the run concludes, hours behind an exclusive run, so run it in the background. When GitHub answers that Actions is disabled on the fork (a 422 from a push
  or dispatch, a 403 from the run list, or the once-per-tick probe), the queue is UNAVAILABLE: it
  pushes nothing, requeues tickets whose push started no run, `submit` exits 75, `status` prints
  the reason and since-time, and the first probe that lists runs again clears it.
- **Rerun in place: `scaffold.py ... --out <same dir> --rerun`** (same branch, `.git` kept,
  `(attempt N)` in the run name). `--diagnostic` marks an informational arm: `announce.py` then
  reports the outcome DIAGNOSTIC (outcomes: HARNESS_ERROR, REGRESSION_FOUND, PASS, DIAGNOSTIC).

- A queued job waits for a free slot; slot turnaround is about 20 s.
- **`pending` waits for the concurrency group, `queued` for a runner.** A run
  on a label no runner carries (`ephemeral`) sits `queued` forever and holds the
  group, so everything behind it is `pending`; from the run list that looks like
  a busy pool. `gh run list --status queued` on the host repo finds it. When only
  the harness was wrong, `lib/redecide.py` re-derives a verdict from a finished
  run's `observations.json` instead of spending a second run.
- **Name the encoding on every text read and write.** `Path.read_text()`
  defaults to cp1252 on Windows; a UTF-8 prompt read that way is mojibake, and
  the model answered it with a single EOS that read as a defect. A selftest
  scans the toolkit for unqualified text I/O.
- `$RUNNER_TEMP` is wiped between jobs (19-20 G baseline observed across runs,
  against 69 G at the end of a heavy one). The OS is persistent.
- No root on Linux. Nothing can break system packages. The `sudo` shim makes that
  checkable rather than assumed; `preamble.ps1` writes the same shim on Windows.
- **Host cache (`lib/host_cache.py`, run by both preambles).** `$HOME` (`/home/ephemeral`) starts
  empty on Linux every job, so `~/.cache/uv` never helped. The preamble picks a per-machine root that
  outlives the job: `AMD_CI_CACHE_ROOT_PIN` if set, then `/mnt/scratch/amd_ci_cache`, the runner root
  beside `_work`, `$RUNNER_TOOL_CACHE`, `/var/tmp` (Linux) or `%LOCALAPPDATA%\amd_ci_cache` (Windows,
  whose profile persists: pip's cache was present on 9 of 9 machines), with at least 60 GiB free.
  Each writable candidate gets a `MARKER.json`; a root an earlier job initialised wins, so the log
  line `candidate ...: REUSED (first used ... by run N, K job(s) before this)` is the proof it
  persists, and `created now` on every candidate of a machine's second job means it does not. It
  exports `AMD_CI_CACHE_ROOT`, `AMD_CI_CACHE_STATE`, and only with `AMD_CI_CACHE_INSTALL=1` also
  `UV_CACHE_DIR` / `PIP_CACHE_DIR` / `UV_LINK_MODE`: the 12-12 scan measured `install.sh` at 35-38 s with a
  reused root, 34-37 s with none (the runners' uv index is a local PyPI mirror) and 67-76 s on a cold
  root, so the uv / pip cache is off the standard path. `host_cache.py torch-venv` (the zoo
  profile, `--windows-rocm-torch`) clones a pre-built ROCm torch venv per (interpreter, index, spec,
  lock hash; an unpinned spec without `--lock` also per UTC day, so an unchanged lock never re-resolves) by hardlinking its site-packages into a fresh
  `venv --without-pip`; the first job builds it in a temp dir renamed into place under a lock, a
  venv whose files changed is rebuilt, at most 4 are kept. A credential in any index URL variable
  turns the cache off. The cache never fails a job: no root means installs download as before.
  `actions/cache` is no substitute: runs restore only their own branch's or the default branch's
  caches (every `amd-ci-*` branch is new) and the fork's 10 GB budget is already 9 GB full.
  Lint E113 fails a torch install with no preamble before it or with the cache dirs overridden;
  W108 flags a direct `pip install torch` that misses the pre-built venv.
- gfx1151's KFD encoding is **`110501`**, read off the machine's
  `gfx_target_version` (11 * 10000 + 5 * 100 + 1). Not `110511`.

## Self-test

```bash
python amd_ci/selftest.py
```

Covers the VOID rule, the added-tests-are-not-a-regression rule, absent-test
handling, that the lint rules fire on the shapes that caused real failures, and
that Windows is reachable while Docker on Windows is still declared a gap. Run it
before trusting a change to the toolkit itself.
