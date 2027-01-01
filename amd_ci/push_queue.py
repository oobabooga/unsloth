#!/usr/bin/env python3
"""Host-wide FIFO for pushing AMD CI branches, so queued runs wait their turn instead of evicting each other.

GitHub keeps one running job plus ONE waiter per concurrency group and a third arrival cancels the
waiter. Every exclusive GPU job joins `amd-ci-gfx1151-gpu` (Linux) or `amd-ci-gfx1151-gpu-windows`,
so sessions pushing at once evict each other's queued measurements. This queue sits in front of the push:

  exclusive  per group, at most one of this host's exclusive tickets is pushed-but-not-running at a
             time; the next is pushed only once EVERY GPU-group job of the previous one has started
             (a chained t0_trial -> m1_cells run is not "running" while m1_cells still has to queue);
             the next is picked round robin across owners (user/workspace_N), least recently served first
  long       an exclusive ticket's lane time is its --est-min, else (hand-written workflow, no scaffold.py
             manifest) its GPU jobs' timeout-minutes (GitHub's 360 when unset). Above
             AMD_CI_QUEUE_EXCLUSIVE_LONG_MIN (150) `submit` refuses it unless
             --long: split it (diffusion_bench -p1/-p2), pass a real --est-min, or queue it with --long;
             a long ticket waits behind short ones until it has waited AMD_CI_QUEUE_LONG_DEFER_MIN (240), and
             is pushed only while the group's GPU is FREE (no ticket of the group running its GPU job): it never
             sits in GitHub's single pending slot, so a short ticket that arrives meanwhile takes that slot and
             goes first (12-12: a 5 min ws6 ticket waited 108 min behind a pending 4 h one). Past
             LONG_DEFER_MIN a waiting long head keeps the slot empty instead, so it is never starved
  packed     on by default (`submit --no-pack` opts a ticket out; AMD_CI_QUEUE_AUTOPACK=0 turns it off host
             wide): waiting single-target exclusive tickets of the same owner and OS with the same flags,
             remote and group, none `--long`, their lane minutes (the measured median of the same kind when
             the ledger below has one, else --est-min) summing to at most the long cap, each dir
             still byte-identical to what its manifest scaffolds to (its own extra files under amd_ci/, a
             repo-local probe / criteria / helper, carried along as an overlay; two members with different
             bytes at one path are not packed together), are
             folded into ONE branch (one gpu_batch job, one group slot, one verdict per target; the
             first target's dependencies are installed for all) and pushed; only then do the members
             follow that pack ticket to its conclusion
  shared     (`scaffold.py --shared-gpu`, suites-only, Windows) runner jobs in flight capped per OS:
             Linux 24 of 28 runners, Windows 14 of 16 (AMD_CI_QUEUE_MAX_SHARED_LINUX / _WINDOWS); a
             ticket counts as many slots as it has jobs on its OS (a Windows branch's linux-control job, seconds
             long, is not counted); per OS the owners take turns as in the exclusive lane, oldest ticket first
             within an owner. A ticket that needs several slots and has waited AMD_CI_QUEUE_LONG_DEFER_MIN keeps
             the slots that free up when its turn comes, so single-slot tickets do not pass it for ever. Another
             user's tick that finds them free leaves them for the owner's tick. Only while its owner's ticks run
             (one in the last AMD_CI_QUEUE_NOTMINE_HOLD_MIN): with nobody to push it, it keeps no slot.
             A run that waits only for hosted jobs gives its slots back after AMD_CI_QUEUE_HOSTED_WAIT_MIN (30)
  evicted    a GPU job cancelled before any of its steps ran goes back to the FRONT of the queue
  unreachable  another user's tick that cannot read a ticket's dir (a 0700 home) holds that ticket's GPU lane
             for its owner's tick up to AMD_CI_QUEUE_NOTMINE_HOLD_MIN (30), never pushing the next one past it
  edited     a workflow edited after submit is re-admitted at push time with submit's rules, keeping its place:
             pushed when its lane is unchanged, else waiting in its new lane; refused only if submit would refuse it
  holds      each finished exclusive run's GPU hold (with its estimate) is kept in queue.json "holds" per
             (owner, kind, OS) for a scaffold.py branch, the kind being its manifest's probe + criteria +
             probe --mode + target count; per (owner, branch family, OS) for a hand-written workflow, the
             family being the branch with its PR numbers, timestamps, digits and -rc / -vN / -retry suffixes
             dropped (amd-ci-r10-lvk, amd-ci-r11-lvk-rc and amd-ci-r12-lvk-v2 share one history). With
             AMD_CI_QUEUE_HOLD_MIN_SAMPLES (3) holds of the key, submit without --est-min plans on their median
             (est_src measured) instead of a timeout bound. submit warns (never refuses) when --est-min is over
             2x off the key's median, else, with no history, when the owner's own past holds ran under half
             (or over twice) of their estimates; the warning is kept on the ticket (est_warning) as well
  verdict    a finished run's verdict (announce.py's annotations) is read once and kept on the ticket ("verdict",
             "verdict_why"), printed by `wait` and `status` and written to events.log in the queue dir. GitHub's
             "success" says only that the job ended well: a --diagnostic run is green when INCONCLUSIVE, a hand-written
             workflow has no verdict at all. The exit code of `wait` still follows GitHub's result
  failed     a push that fails frees its slot at once; three failures (or a deleted dir) end it
  refused    a dir with nothing to test (no workflow, or a probe / criteria / patch the workflow names
             but the commit lacks) is refused at submit and at push, never pushed as an empty commit

  python amd_ci/push_queue.py submit --dir ci_pr123 --branch amd-ci-pr123   # enqueue, dispatch, wait (blocking)
  python amd_ci/push_queue.py submit ... --no-wait                          # enqueue and return at once
  python amd_ci/push_queue.py wait <ticket id|branch> [--until pushed|done] # block on a queued ticket
  python amd_ci/push_queue.py tick                                          # one dispatch pass
  python amd_ci/push_queue.py status                                        # + runners flagged by the last tally
  python amd_ci/push_queue.py runners [--hours 24] [--name RE] [--level host|device]  # per-runner failure tally
  python amd_ci/push_queue.py cancel <ticket id|branch> [--force]          # withdraw a ticket, cancel its run

`submit --no-wait` returns right after the ticket is recorded (well under a 300 s tool limit): a detached
`wait <id> --until pushed` driver (log under the queue dir's drivers/, made 1777, or ~/.cache/amd_ci_queue_drivers/
when that is not writable) keeps ticking until it is pushed. The driver is recorded on the ticket: `status`
says when another user's ticket has no live driver, and an unreachable lane head whose driver exited does not
hold its lane. When no driver can start, submit says the ticket is NOT pushed until `wait <id>` runs.
A plain push refused as non-fast-forward on an amd-ci-* branch no live ticket uses (an earlier ticket's commit)
is retried with --force-with-lease on the sha just read.
A blocking `submit` (or `wait`) can take hours behind an exclusive run: start it in the background.

`cancel` of a pushed ticket whose run does not exist yet, or whose `gh run cancel` GitHub refused (rate
limit, secondary limit), keeps a cancel-pending marker: every tick retries it, cancels the run once it
appears, and drops the marker when the run is cancelled or finished (`status` lists them).

Actions off on the fork: a push, dispatch or run listing answering "Actions has been disabled for this
repository" (HTTP 422) or the Actions-policy 403, or the once-per-tick probe of the fork's run list, marks
the whole queue unavailable (reason + since in queue.json): nothing is pushed, `submit` refuses with
exit 75, `status` shows it, and the first probe that lists runs again clears it.

State lives in a shared lock dir (gpu_queue's when importable, else AMD_CI_QUEUE_DIR or
~/.cache/amd_ci_queue), so every session and workspace on the host sees one queue. Pushing a branch by
hand still works; it just skips the queue.
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import re
import subprocess
import shlex
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

HOST_REPO = "oobabooga/unsloth"
REMOTE = "https://github.com/oobabooga/unsloth.git"
GPU_GROUP = "amd-ci-gfx1151-gpu"
WINDOWS_GPU_GROUP = "amd-ci-gfx1151-gpu-windows"   # diffusion_bench's scaffolder and the Windows template
GPU_GROUPS = (GPU_GROUP, WINDOWS_GPU_GROUP)
# Runner JOBS in flight per OS, of the pool seen in a 14-day audit (2026-12): 28 Linux, 16 Windows
# gfx1151 runners. A couple stay free for exclusive work. AMD_CI_QUEUE_MAX_SHARED sets both (old knob).
# 12-23: 31 distinct Linux runners seen in 7 days, but never over 23 Linux jobs at once, and in 529 min of 24 h a
# job waited for a runner while fewer ran: a higher cap would mostly move the wait to GitHub, so 24 stays.
_BOTH = os.environ.get("AMD_CI_QUEUE_MAX_SHARED")
MAX_SHARED = {"linux": int(os.environ.get("AMD_CI_QUEUE_MAX_SHARED_LINUX", _BOTH or "24")),
              "windows": int(os.environ.get("AMD_CI_QUEUE_MAX_SHARED_WINDOWS", _BOTH or "14"))}
PACK_MAX = int(os.environ.get("AMD_CI_QUEUE_PACK_MAX", "4"))
# Packing is the default for every packable submit (one gpu_batch job: one group slot and one install for up to
# PACK_MAX targets instead of one each); `submit --no-pack` opts one ticket out, AMD_CI_QUEUE_AUTOPACK=0 all.
AUTOPACK = os.environ.get("AMD_CI_QUEUE_AUTOPACK", "1") != "0"
POLL_S = int(os.environ.get("AMD_CI_QUEUE_POLL_S", "120"))
MAX_ATTEMPTS = int(os.environ.get("AMD_CI_QUEUE_MAX_ATTEMPTS", "20"))
MAX_PUSH_FAILURES = 3
# A ticket nobody advanced for this long is an orphan (its session is gone): finished, never pushed late.
MAX_WAIT_H = float(os.environ.get("AMD_CI_QUEUE_MAX_WAIT_H", "72"))
# A `pushed` ticket whose run never showed up holds the exclusive slot for good: finished after this.
NO_RUN_H = float(os.environ.get("AMD_CI_QUEUE_NO_RUN_H", "6"))
GH_TIMEOUT_S = 60
# GitHub's answers when Actions is off for the fork (seen 2026-12-06: dispatch 422, run list 403). Any gh call
# or push that prints one marks the whole queue unavailable: no push can start a run until it is back.
ACTIONS_OFF = re.compile(r"Actions has been disabled for this repository"
                         r"|have the repository Actions policies fine-grained permission"
                         r"|Actions (?:is|are) (?:currently )?disabled", re.I)
EX_TEMPFAIL = 75
# A cancel-pending marker whose run never appeared (or that GitHub kept refusing) is dropped after this.
CANCEL_PENDING_H = float(os.environ.get("AMD_CI_QUEUE_CANCEL_PENDING_H", str(NO_RUN_H)))
PUSH_TIMEOUT_S = 300


def queue_dir() -> Path:
    env = os.environ.get("AMD_CI_QUEUE_DIR")
    if env:
        d = Path(env)
    else:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            import gpu_queue  # noqa: PLC0415  (shared host lock dir when the repo ships it)
            d = Path(gpu_queue.lock_dir()) / "amd_ci_queue"
        except Exception:  # noqa: BLE001
            d = Path.home() / ".cache" / "amd_ci_queue"
    try:
        d.mkdir(parents = True, exist_ok = True)
        if not d.is_dir():
            raise NotADirectoryError(20, "not a directory", str(d))
    except OSError as e:
        raise QueueUnavailable(f"the queue dir {d} cannot be used ({e.strerror or e})") from None
    try:
        os.chmod(d, 0o777)
    except OSError:
        pass
    return d


class QueueUnavailable(RuntimeError):
    """The shared queue dir, its lock or its state cannot be opened or read here (a sandbox that hides it,
    another user's 0600 file, a regular file where the dir should be). main() prints one line for it."""


def _open_lock(path: Path) -> int:
    """A descriptor to flock: created 0666 (whatever the umask), else read-only when another user made
    it 0644. flock only needs an open descriptor, so a read-only one locks just as well."""
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except PermissionError:
        return os.open(path, os.O_RDONLY)
    try:
        os.fchmod(fd, 0o666)
    except OSError:
        pass   # not ours: someone else's file, already open read-write
    return fd


@contextmanager
def locked_state():
    d = queue_dir()
    try:
        fd = _open_lock(d / "queue.lock")
    except OSError as e:
        raise QueueUnavailable(f"{d / 'queue.lock'} cannot be opened ({e.strerror or e})") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = d / "queue.json"
        try:
            state = json.loads(path.read_text(encoding = "utf-8")) if path.exists() else {"tickets": []}
        except (OSError, ValueError) as e:
            raise QueueUnavailable(f"{path} cannot be read ({getattr(e, 'strerror', None) or e})") from None
        yield state
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(state, indent = 1), encoding = "utf-8")
            os.replace(tmp, path)
        except OSError as e:
            raise QueueUnavailable(f"{path} cannot be written ({e.strerror or e})") from None
        try:
            os.chmod(path, 0o666)
        except OSError:
            pass
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


@contextmanager
def tick_lock():
    """One tick at a time host-wide, without blocking: True when this process holds it. The state
    lock is only held to read and to write back, never across a `gh` call or a push."""
    try:
        path = queue_dir() / "tick.lock"
        fd = _open_lock(path)
    except QueueUnavailable as e:
        print(f"push_queue: {e}; this process skips the tick (do not push the branch around the queue)",
              file = sys.stderr)
        yield False
        return
    except OSError as e:
        # not even read-only (a sandbox that hides the shared dir, another user's 0600 file): no tick from
        # here, but the ticket is already queued and the next tick that can take the lock pushes it
        print(f"push_queue: cannot open {path} ({e.strerror or e}); this process skips the tick. The ticket "
              f"stays queued for the next tick; if no other user's tick runs, ask the file's owner to "
              f"`chmod 666 {path}` (do not push the branch around the queue)", file = sys.stderr)
        yield False
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _workflow_docs(directory: Path) -> list[dict]:
    """Every workflow file of the branch, parsed. Unparseable YAML or a missing PyYAML is an error:
    guessing would admit an exclusive workflow as shared."""
    try:
        import yaml  # noqa: PLC0415
    except ImportError:
        raise SystemExit("push_queue needs PyYAML to read the branch's workflow (pip install pyyaml)")
    wf = directory / ".github" / "workflows"
    paths = sorted({*wf.glob("*.yml"), *wf.glob("*.yaml")})
    if not paths:
        raise SystemExit(f"{directory} has no .github/workflows/*.yml; scaffold it first")
    out = []
    for p in paths:
        try:
            doc = yaml.safe_load(p.read_text(encoding = "utf-8")) or {}
        except (OSError, yaml.YAMLError) as e:
            raise SystemExit(f"{p}: unreadable workflow ({e})")
        out.append(doc if isinstance(doc, dict) else {})
    return out


def _jobs(directory: Path) -> list[tuple[str, dict]]:
    return [(str(k), j) for doc in _workflow_docs(directory) for k, j in (doc.get("jobs") or {}).items()
            if isinstance(j, dict)]


def _gpu_group(job: dict) -> str | None:
    """The GPU group a job joins (names compare case-insensitively, as GitHub's do), else None."""
    conc = job.get("concurrency")
    group = conc.get("group") if isinstance(conc, dict) else conc
    g = str(group).strip().casefold() if isinstance(group, str) else ""
    return next((x for x in GPU_GROUPS if x.casefold() == g), None)


def _labels(job: dict) -> list[str]:
    ro = job.get("runs-on")
    if isinstance(ro, dict):
        ro = ro.get("labels")
    return [str(x).lower() for x in (ro if isinstance(ro, list) else [ro] if ro else [])]


def group_scopes(directory: Path) -> set[tuple[str, str]]:
    """(group, "workflow" | "job") for every GPU group the branch joins, workflow-level included."""
    out = set()
    for doc in _workflow_docs(directory):
        if g := _gpu_group(doc):
            out.add((g, "workflow"))
        for j in (doc.get("jobs") or {}).values():
            if isinstance(j, dict) and (g := _gpu_group(j)):
                out.add((g, "job"))
    return out


def workflow_group(directory: Path) -> str | None:
    """The GPU concurrency group the branch joins (workflow or job level), from the parsed YAML, or None."""
    groups = {g for g, _ in group_scopes(directory)}
    if len(groups) > 1:
        raise SystemExit(f"{directory}: jobs join several GPU groups {sorted(groups)}; split the branch")
    return next(iter(groups), None)


_CONTROL_JOB = re.compile(r"linux[-_ ]control", re.I)


def workflow_traits(directory: Path) -> tuple[str, str]:
    """(mode, os) from the parsed workflow: exclusive iff any job joins a GPU group (Linux or Windows)."""
    jobs = _jobs(directory)
    mode = "exclusive" if workflow_group(directory) else "shared"
    # The Windows template also carries a tiny linux-control job; the branch counts as Windows.
    osn = "windows" if any("windows" in _labels(j) for _, j in jobs) else "linux"
    return mode, osn


def control_jobs(directory: Path) -> list[str]:
    """Keys of the linux-control jobs of a Windows branch (by key or name: hand-written workflows rename them)."""
    jobs = _jobs(directory)
    if not any("windows" in _labels(j) for _, j in jobs):
        return []
    return [k for k, j in jobs if "linux" in _labels(j) and _CONTROL_JOB.search(f"{k} {j.get('name') or ''}")]


def workflow_slots(directory: Path, osn: str) -> int:
    """Runner jobs the branch puts on its OS at once: matrix axes multiplied, plus every `include` entry
    (an upper bound: an entry may only decorate an existing leg). The linux-control job is left out: it ends in
    seconds, and counted for the whole run it kept Windows tickets waiting for Linux slots (12-23)."""
    label = "windows" if osn == "windows" else "linux"
    n, control = 0, control_jobs(directory)
    for key, job in _jobs(directory):
        if label not in _labels(job) or key in control:
            continue
        matrix = (job.get("strategy") or {}).get("matrix")
        if not isinstance(matrix, dict):
            n += 1
            continue
        axes = [v for k, v in matrix.items() if k not in ("include", "exclude") and isinstance(v, list)]
        legs = 1
        for v in axes:
            legs *= max(1, len(v))
        inc = matrix.get("include")
        n += max(1, (legs if axes else 0) + (len(inc) if isinstance(inc, list) else 0))
    return n


def slots_by_os(directory: Path, osn: str) -> dict[str, int]:
    """Runner jobs the branch puts on EACH OS (a hand-written Windows branch can hold real Linux jobs too)."""
    got = {name: c for name in ("linux", "windows") if (c := workflow_slots(directory, name))}
    return got or {osn: 1}


def _slot_counts(t: dict) -> dict[str, int]:
    got = t.get("slots_by_os") or {t["os"]: int(t.get("slots", 1))}
    if t["os"] == "windows" and got.get("linux") == 1 and "control_jobs" not in t:
        # Queued by an older copy of this script, which counts the control job.
        return {k: v for k, v in got.items() if k != "linux"} or got
    return got


LAST_SLOT_S = 300.0     # how often a run is asked whether its last slot is free while its other jobs go on
# A run whose unfinished jobs all run elsewhere (a hosted runner) keeps its slots this long after its push: a build
# job of some minutes keeps them for the GPU job behind it, one that never got a machine held one for 6.2 h (12-24).
HOSTED_WAIT_S = float(os.environ.get("AMD_CI_QUEUE_HOSTED_WAIT_MIN", "30")) * 60


def slot_job_names(directory: Path) -> dict[str, list[str]]:
    """The run-time job names behind each OS's slots, and "other" for a job that holds none (linux-control, a
    hosted runner). A matrix job's name ends in an expression, since GitHub appends its axis values."""
    out: dict[str, list[str]] = {}
    control = control_jobs(directory)
    for k, j in _jobs(directory):
        labels = _labels(j)
        osn = "other" if k in control else next((o for o in ("linux", "windows") if o in labels), "other")
        matrix = isinstance((j.get("strategy") or {}).get("matrix"), dict)
        out.setdefault(osn, []).append(str(j.get("name") or k) + ("${{ matrix }}" if matrix else ""))
    return out


def finished_slots(t: dict, jobs: list[dict]) -> dict[str, int]:
    """Slots of a running ticket whose job has completed, per OS. A job whose name fits two OSes (or none) is
    not counted, and a job not listed yet (`needs`) still holds its slot. Pure."""
    pats = {osn: [_name_pattern(n) for n in names] for osn, names in (t.get("job_names") or {}).items()}
    done: dict[str, int] = {}
    seen = set()
    for j in jobs:
        if j.get("status") != "completed" or j.get("databaseId") in seen:
            continue
        seen |= {j["databaseId"]} if j.get("databaseId") else set()
        fits = [osn for osn, ps in pats.items() if any(p.fullmatch(j.get("name") or "") for p in ps)]
        if len(fits) == 1:
            done[fits[0]] = done.get(fits[0], 0) + 1
    return {osn: min(c, done[osn]) for osn, c in _slot_counts(t).items() if done.get(osn)}


def waits_elsewhere(t: dict, jobs: list[dict]) -> bool:
    """Every unfinished job listed for the run is one that holds no slot; a job of ours behind it (`needs`) is not
    listed yet. A name that fits no declared job, or one of ours too, is not taken for a hosted one. Pure."""
    pats = {osn: [_name_pattern(n) for n in names] for osn, names in (t.get("job_names") or {}).items()}
    left = [j for j in jobs if j.get("status") != "completed"]
    return bool(left) and all([osn for osn, ps in pats.items() if any(p.fullmatch(j.get("name") or "") for p in ps)]
                              == ["other"] for j in left)


def _held_slots(t: dict) -> dict[str, int]:
    """What a pushed / running ticket still holds: its slots minus those of the finished jobs of its current run.
    A branch of several jobs kept every slot until its last job ended (28.8 Linux slot hours on 12-23)."""
    counts, fin = _slot_counts(t), t.get("finished") or {}
    if t.get("state") not in ("pushed", "running") or not fin or fin.get("run") != t.get("run_id"):
        return counts
    if t["state"] == "pushed" and float(t.get("jobs_at") or 0) <= float(t.get("pushed_at") or 0):
        return counts      # pushed again since: `run_id` is still the earlier run's
    return {osn: max(0, c - int((fin.get("slots") or {}).get(osn, 0))) for osn, c in counts.items()}


def group_jobs(directory: Path) -> list[str]:
    """Run-time names of the jobs that join a GPU group. A run turns in_progress as soon as ANY
    job starts (the suites job has no group), so only these say whether the GPU job left the
    group's queue or was evicted from it."""
    jobs = _jobs(directory)
    matrix = [k for k, j in jobs if _gpu_group(j) and (j.get("strategy") or {}).get("matrix")]
    if matrix:
        # Legs of a grouped matrix evict each other, and their count is unknown from a partial listing.
        raise SystemExit(f"{directory}: GPU-group job(s) {matrix} use strategy.matrix; scaffold several "
                         f"targets as one serial batch (scaffold.py --pr A,B) instead")
    names = [str(j.get("name") or k) for k, j in jobs if _gpu_group(j)]
    if names:
        others = [str(j.get("name") or k) for k, j in jobs if not _gpu_group(j)]
        templated = [n for n in names if "${{" in n]
        # The run's job listing is matched by these names, EXACTLY: a templated or repeated GPU name, or an
        # ungrouped job whose name could render as one (a diagnostics job `GPU ${{ x }}`), would let a job that
        # is not the measurement release or evict the reservation.
        if templated or len(set(names)) != len(names) or set(names) & set(others) or \
                any(_name_pattern(o).fullmatch(n) for o in others if "${{" in o for n in names):
            raise SystemExit(f"{directory}: GPU-group jobs need unique literal names that no other job can render "
                             f"as (got {names}); the queue matches the run's jobs by name")
        for docs in _workflow_docs(directory):
            dj = {str(k): j for k, j in (docs.get("jobs") or {}).items() if isinstance(j, dict)}
            pairs = _unordered_gpu_pairs(dj)
            if pairs:
                g, a, b = pairs[0]
                raise SystemExit(f"{directory}: {a} and {b} share {g} with no `needs` order between them: one waits as "
                                 f"the group's pending job and any other arrival cancels it. Chain them with "
                                 f"`needs` or use one serial job (scaffold.py --pr A,B emits gpu_batch)")
    return names


def _ancestors(jobs: dict, key: str) -> set[str]:
    pending, seen = [key], set()
    while pending:
        needs = (jobs.get(pending.pop()) or {}).get("needs") or []
        for dep in ([needs] if isinstance(needs, str) else needs):
            if dep in jobs and dep not in seen:
                seen.add(dep)
                pending.append(dep)
    return seen


def _unordered_gpu_pairs(jobs: dict) -> list[tuple[str, str, str]]:
    """(group, a, b) for two jobs of one workflow in one GPU group with no `needs` path between them."""
    out = []
    for group in GPU_GROUPS:
        keys = [k for k, j in jobs.items() if _gpu_group(j) == group]
        anc = {k: _ancestors(jobs, k) for k in keys}
        out += [(group, a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if a not in anc[b] and b not in anc[a]]
    return out


def _name_pattern(name: str) -> re.Pattern:
    """A declared job name as GitHub shows it: `${{ ... }}` expanded to anything, otherwise literal (no
    matrix suffix: GPU-group matrices are refused at submit)."""
    parts = re.split(r"\$\{\{.*?\}\}", name)
    return re.compile(r"\A" + ".*?".join(map(re.escape, parts)) + r"\Z", re.S)


def _ticket_gpu_jobs(ticket: dict, jobs: list[dict]) -> list[dict]:
    names = list(ticket.get("gpu_jobs") or [])
    if names and not any("${{" in n for n in names):
        return [j for j in jobs if (j.get("name") or "") in names]      # admitted literal names: equality only
    if names:   # a ticket queued before names had to be literal
        pats = [_name_pattern(n) for n in names]
        return [j for j in jobs if any(p.fullmatch(j.get("name") or "") for p in pats)]
    return [j for j in jobs if re.search(r"GPU|exclusive", j.get("name") or "")]


def _assign_names(names: list[str], gpu: list[dict]) -> bool:
    """Each declared name met by its OWN job, whatever order the API lists them in (augmenting paths: a broad
    pattern that took the only row a narrower one fits gives it up for another)."""
    pats = [_name_pattern(n) for n in names]
    owner: dict[int, int] = {}

    def take(i: int, seen: set) -> bool:
        for k, j in enumerate(gpu):
            if k in seen or not pats[i].fullmatch(j.get("name") or ""):
                continue
            seen.add(k)
            if k not in owner or take(owner[k], seen):
                owner[k] = i
                return True
        return False
    return all(take(i, set()) for i in range(len(pats)))


def _all_gpu_jobs_started(ticket: dict, gpu: list[dict]) -> bool:
    """Every GPU-group job the workflow declares has left the group's queue. A chained workflow
    (t0_trial -> m1_cells) shows only its first job at first; the second still has to queue for the
    group, and pushing another branch then would make it the group's waiter, evicted or evicting.
    Each declared name must be met by its OWN started job (one record never satisfies two names)."""
    if not gpu or any(j.get("status") not in ("in_progress", "completed") for j in gpu):
        return False
    names = list(ticket.get("gpu_jobs") or [])
    if not names:
        return True
    if not any("${{" in n for n in names):
        from collections import Counter  # noqa: PLC0415
        # Each declared name by its OWN started job: one record never satisfies two declarations.
        return not (Counter(names) - Counter(j.get("name") for j in gpu))
    return _assign_names(names, gpu)


def _job_ran_steps(job: dict) -> bool:
    return any(s.get("conclusion") in ("success", "failure") for s in job.get("steps") or [])


def _group(t: dict) -> str:
    return t.get("group") or (WINDOWS_GPU_GROUP if t.get("os") == "windows" else GPU_GROUP)


def _cap(max_shared, osn: str) -> int:
    if isinstance(max_shared, dict):
        return int(max_shared.get(osn, MAX_SHARED.get(osn, 12)))
    return int(max_shared if max_shared is not None else MAX_SHARED.get(osn, 12))


_WS_RE = re.compile(r"[/\\]([^/\\]+)[/\\](workspace_[^/\\]+)(?:[/\\]|$)")


# One exclusive run holds the GPU lane for every session on the host: 4-5 h custom llama.cpp sweeps on
# 12-10 put the Linux lane's p90 wait at 111 min. Above this a ticket needs --long (or a split / --est-min).
EXCL_LONG_MIN = float(os.environ.get("AMD_CI_QUEUE_EXCLUSIVE_LONG_MIN", "150"))
LONG_DEFER_S = float(os.environ.get("AMD_CI_QUEUE_LONG_DEFER_MIN", "240")) * 60
GH_DEFAULT_TIMEOUT_MIN = 360   # GitHub's job timeout when timeout-minutes is unset
# Another user's tick cannot read a ticket in a 0700 home (NotMine). Skipping it let that tick push the next
# ticket, past the round robin and long_deferred (12-11: a short ws81 ticket waited 238 min while two --long
# ones went). Its lane is held this long for its owner's own tick (a live `wait` driver ticks every POLL_S).
NOTMINE_HOLD_S = float(os.environ.get("AMD_CI_QUEUE_NOTMINE_HOLD_MIN", "30")) * 60
# Measured exclusive GPU hold per (owner, workflow): the last HOLD_KEEP runs, and the samples a warning needs.
HOLD_KEEP = 20
HOLD_MIN_SAMPLES = int(os.environ.get("AMD_CI_QUEUE_HOLD_MIN_SAMPLES", "3"))
EST_OFF_RATIO = 2.0
# The owner-ratio fallback of est_warning: the newest OWNER_RATIO_LAST runs, silent inside OWNER_RATIO_OK.
OWNER_RATIO_LAST = 5
OWNER_RATIO_OK = (0.5, 1.5)
# A ticket whose lane time is over this never waits in GitHub's single pending slot behind a running GPU job
# (pending_long): it is pushed once the lane is free, so a short ticket arriving meanwhile is not stuck behind it.
PENDING_MAX_MIN = float(os.environ.get("AMD_CI_QUEUE_PENDING_MAX_MIN", str(EXCL_LONG_MIN)))
# A ticket estimated at SHORT_MIN or less goes ahead of the others within a priority (exclusive_order), round robin
# kept inside each class. Replayed on the 12-13/12-14 exclusive history (scripts: scan1214_amd_lane_sim.py) every
# stronger rule did worse: a 60 min pending cap or estimate buckets with aging pushed PR checks with a cautious
# --est-min (est 60-120, held 2-66 min) behind measurement series (PR p90 106 -> 156-181 min). The lane was
# capacity-bound (two owners' 60-170 min series), so ordering alone cannot cut those waits.
SHORT_MIN = float(os.environ.get("AMD_CI_QUEUE_SHORT_MIN", "30"))


def gpu_lane_minutes(directory: Path) -> int:
    """Upper bound on the minutes the branch holds its GPU lane: the timeout-minutes of every job that joins
    a GPU group (each matrix leg queues in the group on its own), or of every job when the workflow itself
    joins one. A GPU job without timeout-minutes counts GitHub's 360."""
    total = 0
    for doc in _workflow_docs(directory):
        whole = bool(_gpu_group(doc))
        for j in (doc.get("jobs") or {}).values():
            if not isinstance(j, dict) or not (whole or _gpu_group(j)):
                continue
            try:
                mins = int(j.get("timeout-minutes") or GH_DEFAULT_TIMEOUT_MIN)
            except (TypeError, ValueError):   # an expression (${{ ... }}): count the default
                mins = GH_DEFAULT_TIMEOUT_MIN
            matrix = (j.get("strategy") or {}).get("matrix")
            legs = 1
            if isinstance(matrix, dict):
                for k, v in matrix.items():
                    if k not in ("include", "exclude") and isinstance(v, list):
                        legs *= max(1, len(v))
                inc = matrix.get("include")
                legs = max(1, (legs if any(isinstance(v, list) for k, v in matrix.items()
                                           if k not in ("include", "exclude")) else 0)
                           + (len(inc) if isinstance(inc, list) else 0))
            total += mins * legs
    return total


def long_deferred(t: dict, now: float) -> bool:
    """A --long exclusive ticket yields the lane to short ones until it has waited LONG_DEFER_S."""
    return bool(t.get("long")) and now - float(t.get("created") or 0) < LONG_DEFER_S


def pending_long(t: dict) -> bool:
    """A ticket that must not take the group's pending slot while another run holds the GPU: --long, or an
    estimate (--est-min, or a hand-written workflow's timeout-minutes) over PENDING_MAX_MIN."""
    try:
        est = float(t.get("est_min") or 0)
    except (TypeError, ValueError):
        est = 0.0
    return bool(t.get("long")) or est > PENDING_MAX_MIN


def gpu_busy(tickets: list[dict], group: str) -> bool:
    """A ticket of the group is running and its GPU job(s) have not all finished yet (gpu_done is set by
    apply_run once every GPU-group job completed, while the rest of the run may still go on)."""
    return any(t.get("mode") == "exclusive" and _group(t) == group and t["state"] == "running"
               and not t.get("gpu_done") for t in tickets)


def lane_pick(tickets: list[dict], group: str, now: float | None = None) -> dict | None:
    """The ticket to push into the group's pending slot now, or None. Pure (given `now`).

    exclusive_order()'s head while the GPU is free. While a run holds the GPU, a pending_long ticket is passed
    over (it would block the one pending slot for hours), and the next ticket in the same round-robin order
    goes instead, so cross-owner fairness is kept among the short ones. A long head that has already waited
    LONG_DEFER_S is not passed over again: the slot stays empty and it is pushed the moment the GPU frees."""
    now = time.time() if now is None else now
    order = exclusive_order(tickets, group, now)
    if not order or not gpu_busy(tickets, group):
        return order[0] if order else None
    for t in order:
        if not pending_long(t):
            return t
        if not long_deferred(t, now):
            return None
    return None


def owner(t: dict) -> str:
    """Who a ticket is fair-shared for: `user/workspace_N` from its dir when it lives in a workspace,
    else its user. One workspace's sweep of multi-hour timing branches is one owner, not N."""
    m = _WS_RE.search(str(t.get("dir") or ""))
    return f"{m.group(1)}/{m.group(2)}" if m else str(t.get("user") or "")


_FAMILY_DROP = re.compile(r"\A(?:rc|v|retry|try|attempt|again|redo)?\Z")


def hold_family(name: str) -> str:
    """The branch family a hold history is kept for: `amd-ci-` dropped, then per `-`/`_` token every digit run
    removed (PR numbers, rounds, timestamps, versions) and rerun suffixes (rc, vN, retry, ...) dropped.
    amd-ci-r10-lrocm-rc -> r-lrocm; amd-ci-pr22954-mem -> pr-mem; amd-ci-am18-excl -> am-excl."""
    s = re.sub(r"\Aamd-ci-", "", str(name or "").strip().lower())
    toks = [re.sub(r"\d+", "", x) for x in re.split(r"[-_./]+", s)]
    toks = [x for x in toks if not _FAMILY_DROP.match(x)]
    return "-".join(toks) or "_"


def workflow_key(directory: Path) -> str:
    """The workflow file stem(s) of a branch dir: the second half of the hold ledger's key."""
    wf = directory / ".github" / "workflows"
    return ",".join(sorted({p.stem for p in (*wf.glob("*.yml"), *wf.glob("*.yaml"))}))


def _probe_family(probe) -> str:
    """A probe file's family: its stem without `_probe`, then hold_family's digit / rerun-token cleaning, so one
    experiment's variants (h3_patch_embed_probe, a8r10_probe, a7r9_probe) share history with their siblings."""
    stem = re.sub(r"_?probe\Z", "", Path(str(probe or "")).stem)
    return hold_family(stem.replace("_", "-"))


def scaffold_kind(spec) -> str | None:
    """What a scaffold.py branch runs, from its manifest (amd_ci_batch.json): the probe family and criteria stem of
    each target, plus the probe's --mode when it passes one. None for a hand-written workflow. 12-14: keyed by the
    exact probe and target count, 0 of 8 kind keys reached the 3 samples a measured estimate needs."""
    if not isinstance(spec, dict) or not isinstance(spec.get("targets"), list) or not spec["targets"]:
        return None
    parts = set()
    for x in spec["targets"]:
        if not isinstance(x, dict):
            continue
        crit = Path(str(x.get("criteria") or "")).stem
        m = re.search(r"--mode[ =](\S+)", str(x.get("probe_args") or ""))
        parts.add("+".join(q for q in (_probe_family(x.get("probe")), crit, m.group(1) if m else "") if q))
    if not parts:
        return None
    return "kind:" + ",".join(sorted(parts))


def hold_owner(t: dict) -> str:
    """The hold history's owner: the unix user (12-14: per workspace, 62 of 65 keys never reached 3 samples)."""
    return str(t.get("user") or owner(t).split("/", 1)[0])


def hold_key(t: dict) -> str | None:
    """user|kind|os for a scaffold.py branch (probe family + criteria + probe --mode, from its manifest), else
    user|family|os for a hand-written workflow, the family coming from the branch name."""
    kind = scaffold_kind(t.get("spec"))
    if kind:
        return f"{hold_owner(t)}|{kind}|{t.get('os') or 'linux'}"
    name = t.get("branch") or t.get("wf_key")
    if not name:
        return None
    return f"{hold_owner(t)}|{hold_family(name)}|{t.get('os') or 'linux'}"


def _norm_hold_key(k: str) -> str:
    """A ledger key in today's form: an older `user/workspace_N|...` owner becomes the user, and an older
    `kind:probe+crit+mode/N` part the probe family without the target count."""
    own, _, rest = str(k).partition("|")
    own = own.split("/", 1)[0]
    kind, sep, osn = rest.rpartition("|")
    if kind.startswith("kind:"):
        parts = set()
        for part in re.sub(r"/\d+\Z", "", kind[5:]).split(","):
            bits = part.split("+")
            parts.add("+".join([_probe_family(bits[0])] + bits[1:]) if bits and bits[0] else part)
        kind = "kind:" + ",".join(sorted(parts))
    return f"{own}|{kind}{sep}{osn}"


def _past_holds(state: dict, key: str | None) -> list[dict]:
    """The ledger entries of `key`, older keys that normalize to it included, oldest first."""
    if not key:
        return []
    out = [x for k, xs in (state.get("holds") or {}).items() if k == key or _norm_hold_key(k) == key
           for x in xs or [] if isinstance(x, dict)]
    return sorted(out, key = lambda x: float(x.get("t") or 0))


def measured_est(state: dict, key: str | None) -> tuple[float, int] | None:
    """(median GPU hold, samples) of the key's past runs once it has HOLD_MIN_SAMPLES of them, else None."""
    past = [float(x["min"]) for x in _past_holds(state, key) if x.get("min") is not None][-HOLD_KEEP:]
    if len(past) < HOLD_MIN_SAMPLES:
        return None
    return round(_median(past), 1), len(past)


def owner_ratios(state: dict, own: str, last: int | None = None) -> list[float]:
    """hold / estimate of the owner's (unix user's) finished exclusive runs that had an estimate, oldest first: the
    ledger's entries (each carries `est`) plus finished tickets still in the queue whose hold is not in the ledger
    yet. Packs excluded. `last`: only the newest that many (12-14: estimates got better while the ratio still
    averaged old runs, so the warning was closer than --est-min on 8 of 19 runs)."""
    out, seen = [], set()
    for k, xs in (state.get("holds") or {}).items():
        if str(k).partition("|")[0].split("/", 1)[0] != own:
            continue
        for x in xs or []:
            if isinstance(x, dict) and x.get("est") and x.get("min") is not None:
                out.append((float(x.get("t") or 0), float(x["min"]) / float(x["est"])))
                seen.add(x.get("id"))
    for t in state.get("tickets") or []:
        if (t.get("hold_min") is not None and t.get("est_min") and not t.get("members")
                and hold_owner(t) == own and t.get("id") not in seen):
            out.append((float(t.get("created") or 0), float(t["hold_min"]) / float(t["est_min"])))
    ratios = [r for _, r in sorted(out) if r > 0]
    return ratios[-last:] if last else ratios


def _iso_ts(s) -> float | None:
    import calendar  # noqa: PLC0415
    try:
        return float(calendar.timegm(time.strptime(str(s)[:19], "%Y-%m-%dT%H:%M:%S")))
    except (TypeError, ValueError):
        return None


def gpu_hold_minutes(gpu: list[dict]) -> float | None:
    """Minutes from the first GPU-group job's start to the last one's end, from the run's jobs listing."""
    starts = [x for x in (_iso_ts(j.get("startedAt")) for j in gpu) if x]
    ends = [x for x in (_iso_ts(j.get("completedAt")) for j in gpu) if x]
    if not starts or not ends or max(ends) <= min(starts):
        return None
    return (max(ends) - min(starts)) / 60


def record_holds(state: dict, tickets: list[dict], now: float | None = None) -> None:
    """Move each finished exclusive ticket's measured hold (hold_min) into state["holds"] once. Packs are left
    out: their hold covers several members' work."""
    now = time.time() if now is None else now
    holds = state.setdefault("holds", {})
    for t in tickets:
        if t.get("hold_min") is None or t.get("hold_recorded") or t.get("members"):
            continue
        t["hold_recorded"] = True
        k = hold_key(t)
        if k:
            entry = {"min": round(float(t["hold_min"]), 1), "t": round(now)}
            if t.get("est_min"):
                entry.update(est = float(t["est_min"]), id = t.get("id"))
            holds[k] = (holds.get(k) or [])[-(HOLD_KEEP - 1):] + [entry]


def est_warning(state: dict, key: str | None, est_min: float | None, src: str = "--est-min") -> str | None:
    """A warning when est_min is more than EST_OFF_RATIO off the median of the key's past holds; with too few
    of those, when the owner's median hold/estimate ratio (owner_ratios) is over EST_OFF_RATIO off 1. Else None."""
    past = [float(x["min"]) for x in _past_holds(state, key) if x.get("min") is not None][-HOLD_KEEP:]
    if est_min is None:
        return None
    if len(past) < HOLD_MIN_SAMPLES:
        own = (key or "").split("|", 1)[0]
        ratios = owner_ratios(state, own, last = OWNER_RATIO_LAST) if own else []
        if len(ratios) < HOLD_MIN_SAMPLES:
            return None
        r = _median(ratios)
        if r <= 0 or OWNER_RATIO_OK[0] <= r <= OWNER_RATIO_OK[1]:
            return None
        return (f"WARNING: estimate {est_min:.0f} min ({src}): {own}'s last {len(ratios)} exclusive runs held a median "
                f"{r * 100:.0f}% of their estimates, so this one likely holds the lane ~{est_min * r:.0f} min; pass an "
                f"--est-min near what it really takes (queued anyway)")
    med = _median(past)
    if med <= 0 or (est_min <= med * EST_OFF_RATIO and est_min >= med / EST_OFF_RATIO):
        return None
    return (f"WARNING: estimate {est_min:.0f} min ({src}) is over {EST_OFF_RATIO:g}x off the median GPU hold "
            f"{med:.0f} min of the last {len(past)} runs of {key}; pass an --est-min near what it really takes "
            f"(queued anyway)")


def size_bucket(t: dict, now: float) -> int:
    """0: estimated at SHORT_MIN or less; 1: anything else (no estimate included). exclusive_order serves 0 first,
    except while a --long ticket past LONG_DEFER_S waits (then nothing passes it). No aging: replayed, aging
    every ticket (at 120 or 240 min) pushed PR checks behind measurement series (PR p90 106 -> 128-181 min)."""
    try:
        return 0 if t.get("est_min") is not None and float(t["est_min"]) <= SHORT_MIN else 1
    except (TypeError, ValueError):
        return 1


def _turns(waiting: list[dict], pushed: list[dict]) -> dict[str, tuple[int, float]]:
    """{ticket id: (round, last push)}: an owner's k-th waiting ticket of a priority is in round k, and within a
    round the owner whose newest push among `pushed` is oldest (or who has none) goes first."""
    served: dict[str, float] = {}
    for t in pushed:
        if t.get("pushed_at"):
            served[owner(t)] = max(served.get(owner(t), 0.0), float(t["pushed_at"]))
    rank: dict[tuple, int] = {}
    out = {}
    for t in sorted(waiting, key = lambda t: (t.get("priority", 0), t["created"])):
        k = (t.get("priority", 0), owner(t))
        rank[k] = rank.get(k, -1) + 1
        out[t["id"]] = (rank[k], served.get(owner(t), 0.0))
    return out


def shared_order(tickets: list[dict]) -> list[dict]:
    """Waiting shared tickets in the order they get slots: evictions first, then the exclusive lane's round robin
    across owners, per OS. Oldest first alone let one PR's 310 tickets hold up every other workspace (12-23). Pure."""
    turn = {}
    for osn in {t["os"] for t in tickets}:
        lane = [t for t in tickets if t["mode"] == "shared" and t["os"] == osn]
        turn.update(_turns([t for t in lane if t["state"] == "waiting"], lane))
    return sorted((t for t in tickets if t["id"] in turn),
                  key = lambda t: (t.get("priority", 0), *turn[t["id"]], t["created"]))


def exclusive_order(tickets: list[dict], group: str, now: float | None = None) -> list[dict]:
    """Waiting exclusive tickets of one GPU group in the order the lane serves them. Pure (given `now`).

    Round robin across owners within a priority (evictions, priority -1, still go first): the owner whose
    last exclusive push in this group is OLDEST (or who never pushed) goes next, oldest ticket first. FIFO
    alone let one workspace queue a run of 2-4 h timing sweeps (2026-12-08: ws81's C4 coverage, seven
    branches) ahead of every other session's single measurement. Within a priority a --long ticket goes after
    the short ones until it has waited LONG_DEFER_S (long_deferred), so one 4 h sweep does not make every
    10 min check wait behind it. Then a ticket estimated at SHORT_MIN or less ahead of the rest (size_bucket);
    round robin within each."""
    now = time.time() if now is None else now
    lane = [t for t in tickets if t.get("mode") == "exclusive" and _group(t) == group]
    waiting = [t for t in lane if t["state"] == "waiting"]
    # Owners with several waiting tickets get one turn per round.
    turn = _turns(waiting, lane)
    # A --long ticket past LONG_DEFER_S is not passed over again, by a short ticket either: no size order then.
    sized = not any(t.get("long") and not long_deferred(t, now) for t in waiting)
    return sorted(waiting, key = lambda t: (t.get("priority", 0), long_deferred(t, now),
                                            size_bucket(t, now) if sized else 0, *turn[t["id"]], t["created"]))


def keeps_slots(t: dict, now: float) -> bool:
    """A shared ticket that needs several slots, has waited LONG_DEFER_S, and whose owner still ticks: free slots are
    kept for it. Every tick of the owner can push it, so a hold ends at its next one, or NOTMINE_HOLD_S after the
    last one (12-24: amd-ci-r915-acc kept a slot for hours that nobody could give it)."""
    return (t["mode"] == "shared" and max(_slot_counts(t).values()) > 1 and now - t["created"] >= LONG_DEFER_S
            and now - float(t.get("owner_tick_at") or 0) < NOTMINE_HOLD_S)


def plan(tickets: list[dict], max_shared: int | dict | None = None, now: float | None = None,
         passed: list[dict] | tuple = ()) -> list[str]:
    """Ticket ids to push now. Pure (given `now`): selftest drives it directly.

    exclusive: per GPU group, nothing pushed while one of ours is still `pushed` (waiting in GitHub's
               group, or a chained GPU job of it still has to queue); the next one is exclusive_order()'s
               head (round robin across owners), not simply the oldest; while a run holds the GPU a long
               ticket is passed over for the next short one (lane_pick), so it never sits in the pending slot.
    shared: per OS, the unfinished runner jobs of pushed + running tickets stay at or under the OS cap (an int
            caps every OS alike); a ticket larger than the cap goes alone once nothing is in flight.
            In shared_order()'s order; one that does not fit is passed over, unless keeps_slots().
            While tickets of other owners wait for the same OS, an owner holds at most half of its cap (12-25: one had
            167 of 249 Linux runner hours, and the median wait of all went from 7 to 33 min). Its later tickets do not
            pass the one that is held back. What the others leave free is anyone's; nothing that runs is stopped.
    passed: waiting tickets this tick cannot push. They count as waiting while their owner ticks (NOTMINE_HOLD_S).
    """
    now = time.time() if now is None else now
    live = [t for t in tickets if t["state"] in ("waiting", "pushed", "running")]
    out: list[str] = []
    blocked = {_group(t) for t in live if t["mode"] == "exclusive" and t["state"] == "pushed"}
    inflight: dict[str, int] = {}
    has: dict[tuple, int] = {}       # (owner, OS): the slots of that owner
    for t in live:
        if t["mode"] == "shared" and t["state"] in ("pushed", "running"):
            for osn, c in _held_slots(t).items():
                inflight[osn] = inflight.get(osn, 0) + c
                has[owner(t), osn] = has.get((owner(t), osn), 0) + c

    def fits(osn: str, need: int) -> bool:
        # A zero cap admits nothing; otherwise a ticket larger than the cap goes alone once that OS is empty.
        cap, used = _cap(max_shared, osn), inflight.get(osn, 0)
        return cap > 0 and (used + need <= cap or used == 0)
    for t in sorted(live, key = lambda t: (t.get("priority", 0), t["created"])):
        if t["state"] == "waiting" and t["mode"] == "exclusive" and _group(t) not in blocked:
            pick = lane_pick(live, _group(t))
            if pick:
                out.append(pick["id"])
            blocked.add(_group(t))
    order = shared_order(tickets)
    half = lambda osn: (_cap(max_shared, osn) + 1) // 2  # noqa: E731
    line: dict[str, dict[str, set]] = {}     # OS: {owner: ids of its tickets that wait for slots the others could leave them}
    for t in order + [t for t in passed if t["mode"] == "shared" and t["state"] == "waiting"]:
        if now - max(float(t.get("owner_tick_at") or 0), t["created"]) < NOTMINE_HOLD_S:
            for osn, c in _slot_counts(t).items():
                if c <= _cap(max_shared, osn) - half(osn):
                    line.setdefault(osn, {}).setdefault(owner(t), set()).add(t["id"])

    def over_half(t: dict, osn: str, need: int) -> bool:
        own = has.get((owner(t), osn), 0)
        # one that alone needs more than half goes once its owner has nothing else there; an evicted one had its turn
        return (own > 0 and own + need > half(osn) and t.get("priority", 0) >= 0
                and any(ids for o, ids in line.get(osn, {}).items() if o != owner(t)))
    held: set[str] = set()   # an OS whose free slots are kept for a ticket that needs several
    later: list[dict] = []
    for rest in (False, True):       # then what the others left free
        behind: set[tuple] = set()
        for t in later if rest else order:
            counts, own = _slot_counts(t), owner(t)
            if held & set(counts):
                continue
            if any((own, osn) in behind or over_half(t, osn, c) for osn, c in counts.items()):
                behind.update((own, osn) for osn in counts)
                if not rest:
                    later.append(t)
                continue
            if all(fits(osn, c) for osn, c in counts.items()):
                out.append(t["id"])
                for osn, c in counts.items():
                    inflight[osn] = inflight.get(osn, 0) + c
                    has[own, osn] = has.get((own, osn), 0) + c
                    line.get(osn, {}).get(own, set()).discard(t["id"])
            elif keeps_slots(t, now):
                held.update(osn for osn, c in counts.items() if c > 1)
    return out


def note_measured(state: dict, tickets: list[dict]) -> None:
    """hold_est on every waiting exclusive ticket whose key has a measured median (measured_est), for packing: the
    finished runs held the GPU 2.3x (Linux) and 1.8x (Windows) shorter than their --est-min."""
    for t in tickets:
        if t["state"] == "waiting" and t.get("mode") == "exclusive" and not t.get("members"):
            meas = measured_est(state, hold_key(t))
            if meas:
                t["hold_est"] = meas[0]
            else:
                t.pop("hold_est", None)


def pack_minutes(t: dict) -> float:
    """Lane minutes a ticket counts for in a pack: measured when known (note_measured), else its estimate."""
    return float(t.get("hold_est") or t.get("est_min") or 0)


def pack_mates(t: dict, tickets: list[dict], limit: int = PACK_MAX) -> list[dict]:
    """Waiting exclusive tickets to fold into `t`'s push: same pack key (OS, scaffold flags, remote,
    group; unset for a `--no-pack` ticket), same user (the pack dir is made beside their dirs) and owner
    (user/workspace: the round robin serves owners, so a pack never carries another workspace's work), same
    OS, remote and GPU group, single target each, never a `--long` ticket, oldest first, and only while the
    members' pack_minutes sum to at most the long cap. Pure."""
    if not t.get("pack_key") or limit < 2 or t.get("long"):
        return []
    mates = [w for w in tickets if w is not t and w["state"] == "waiting" and w["mode"] == "exclusive"
             and w.get("pack_key") == t["pack_key"] and w.get("user") == t.get("user") and not w.get("members")
             and owner(w) == owner(t) and w.get("os") == t.get("os") and not w.get("long")
             and w.get("remote", REMOTE) == t.get("remote", REMOTE) and _group(w) == _group(t)]
    mates.sort(key = lambda w: (w.get("priority", 0), w["created"]))
    out, total = [], pack_minutes(t)
    for w in mates:
        if len(out) >= limit - 1:
            break
        if total + pack_minutes(w) > EXCL_LONG_MIN:
            continue
        total += pack_minutes(w)
        out.append(w)
    return out


CANCEL_GRACE_S = max(60, 3 * POLL_S)


def _requeue(ticket: dict) -> None:
    ticket.pop("cancel_seen_at", None)
    ticket["attempts"] = ticket.get("attempts", 0) + 1
    if ticket["attempts"] >= MAX_ATTEMPTS:
        ticket["state"], ticket["conclusion"] = "done", "evicted"
    else:
        ticket["state"], ticket["priority"] = "waiting", -1


def apply_run(ticket: dict, run: dict | None, gpu_steps_ran: bool | None, jobs: list[dict] | None = None) -> None:
    """Advance a pushed / running ticket from its latest run. An eviction requeues at the front.

    With `jobs` (the run's jobs) an exclusive ticket is judged by its GPU-group jobs: `running` only
    once one of them has started, and evicted when one was cancelled without running a step, even
    if the suites job ran. Without them, the run's own status decides (a run with no other job)."""
    if run is None:
        return
    ticket["run_id"] = run.get("databaseId")
    ticket.pop("provisional", None)        # its run exists, so the push really reached the remote
    gpu = _ticket_gpu_jobs(ticket, jobs) if jobs and ticket.get("mode") == "exclusive" else []
    if gpu and any(j.get("conclusion") == "cancelled" and not _job_ran_steps(j) for j in gpu):
        _requeue(ticket)   # evicted from the group; the suites job may still be running
        return
    if (ticket.get("mode") == "exclusive" and ticket.get("group_scope") != "workflow"
            and run.get("status") == "completed" and run.get("conclusion") == "cancelled"
            and gpu_steps_ran is None and not _all_gpu_jobs_started(ticket, gpu)):
        # A cancelled run whose listing does not (yet) show every GPU job: an evicted job may simply be missing
        # from an incomplete response. Hold the ticket a few polls before calling it finished.
        first = ticket.setdefault("cancel_seen_at", time.time())
        if time.time() - first < CANCEL_GRACE_S:
            return
    if gpu:
        if run.get("status") == "completed":
            ticket["state"], ticket["conclusion"] = "done", run.get("conclusion")
            if ticket.get("members") and jobs:
                ticket["member_conclusions"] = member_conclusions(ticket, jobs)
            _note_hold(ticket, gpu)
        elif _all_gpu_jobs_started(ticket, gpu):
            ticket["state"] = "running"
            ticket.setdefault("gpu_started_at", time.time())
            if all(j.get("status") == "completed" for j in gpu) and \
                    (not ticket.get("gpu_jobs") or len(gpu) >= len(ticket["gpu_jobs"])):
                ticket["gpu_done"] = True    # the GPU is free again; the suites job may still be running
        return
    if run.get("status") in ("in_progress",):
        # An exclusive ticket keeps its reservation until a jobs listing shows every GPU job started:
        # a missing or partial listing (only the suites job yet) proves nothing about the GPU job. A
        # workflow-level group is left as a whole: the run in progress has it.
        if ticket.get("mode") != "exclusive" or ticket.get("group_scope") == "workflow":
            ticket["state"] = "running"
            if ticket.get("mode") == "exclusive":
                ticket.setdefault("gpu_started_at", time.time())
    elif run.get("status") == "completed":
        if run.get("conclusion") == "cancelled" and gpu_steps_ran is False and ticket["state"] == "pushed":
            _requeue(ticket)
        else:
            ticket["state"], ticket["conclusion"] = "done", run.get("conclusion")
            if ticket.get("mode") == "exclusive":
                _note_hold(ticket, [])


def _note_hold(ticket: dict, gpu: list[dict]) -> None:
    """hold_min on a finished exclusive ticket whose GPU work ran: the jobs' own timestamps, else the time
    since a tick first saw it running. A cancelled run is left out (a user's cancel says nothing of its length)."""
    if ticket.get("conclusion") == "cancelled" or ticket.get("hold_min") is not None:
        return
    m = gpu_hold_minutes(gpu)
    if m is None and ticket.get("gpu_started_at"):
        m = (time.time() - float(ticket["gpu_started_at"])) / 60
    if m is not None and m > 0:
        ticket["hold_min"] = round(m, 1)


def member_conclusions(pack: dict, jobs: list[dict]) -> dict[str, str]:
    """Per member ticket of a pack, from the batch job's own steps: success when its `Differential (qN, PR ..)`
    step succeeded and every `[qN] ...` job of its own did; a sibling's failure is not this member's."""
    batch = next((j for j in jobs if str(j.get("name") or "").startswith("GPU measurement")), None)
    steps = {str(s.get("name") or ""): s.get("conclusion") for s in (batch or {}).get("steps") or []}
    out = {}
    for k, mid in enumerate(pack.get("members") or [], 1):
        label = f"q{k}"
        diff = next((c for n, c in steps.items() if n.startswith(f"Differential ({label}, PR ")), None)
        own = [j.get("conclusion") for j in jobs if str(j.get("name") or "").startswith(f"[{label}] ")]
        out[mid] = "success" if diff == "success" and all(c == "success" for c in own) else "failure"
    return out


# Set by any gh call / push of this process whose output says Actions is off (reason), read by tick().
_ACTIONS_OFF_SEEN: list[str] = []


def note_actions_off(text: str) -> bool:
    """Record `text` when it is GitHub's Actions-disabled answer. True when it was."""
    m = ACTIONS_OFF.search(text or "")
    if m:
        line = next((ln.strip() for ln in text.splitlines() if ACTIONS_OFF.search(ln)), m.group(0))
        _ACTIONS_OFF_SEEN.append(line[-300:])
    return bool(m)


def _gh(args: list[str]) -> tuple[int | None, str, str]:
    """(returncode, stdout, stderr) of one gh call; None as returncode on a timeout or a missing gh."""
    try:
        p = subprocess.run(["gh", *args], capture_output = True, text = True, errors = "replace", timeout = GH_TIMEOUT_S)
    except (subprocess.TimeoutExpired, OSError) as e:
        return None, "", str(e)
    if p.returncode != 0:
        note_actions_off(p.stderr + "\n" + p.stdout)
    return p.returncode, p.stdout, p.stderr


def _gh_json(args: list[str]):
    rc, out, _err = _gh(args)
    try:
        return json.loads(out) if rc == 0 and out.strip() else None
    except ValueError:
        return None


def probe_actions() -> tuple[bool | None, str]:
    """One cheap read of the fork's run list: (True, "") when Actions answers, (False, reason) when GitHub
    says Actions is off, (None, why) when the probe itself could not tell (network, rate limit, auth)."""
    rc, out, err = _gh(["api", f"repos/{HOST_REPO}/actions/runs?per_page=1", "--jq", ".total_count"])
    if rc == 0:
        return True, ""
    text = (err or "") + "\n" + (out or "")
    m = ACTIONS_OFF.search(text)
    if m:
        return False, next((ln.strip() for ln in text.splitlines() if ACTIONS_OFF.search(ln)), m.group(0))[-300:]
    return None, (err or out or f"rc {rc}").strip()[-200:]


def unavailable(state: dict) -> dict | None:
    """The queue-wide outage record ({reason, since, checked}) or None."""
    u = state.get("unavailable")
    return u if isinstance(u, dict) and u.get("reason") else None


def mark_unavailable(state: dict, reason: str, now: float | None = None) -> None:
    now = time.time() if now is None else now
    u = unavailable(state)
    if u:
        u["checked"] = now
        u["reason"] = reason[-300:]
    else:
        state["unavailable"] = {"reason": reason[-300:], "since": now, "checked": now}


def clear_unavailable(state: dict) -> dict | None:
    return state.pop("unavailable", None)


def _fmt_since(u: dict) -> str:
    since = u.get("since") or 0
    return f"{time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(since))} ({(time.time() - since) / 3600:.1f} h ago)"


def unavailable_line(u: dict) -> str:
    return (f"AMD CI queue UNAVAILABLE since {_fmt_since(u)}: Actions is off on {HOST_REPO} ({u.get('reason')}); "
            f"nothing is pushed until a probe lists runs again. Ask the fork owner to re-enable Actions; "
            f"do not push around the queue")


def _gq():
    """gh_graphql (scripts/ in the repo, the root in a workspace) when GraphQL should be tried first
    (GH_GRAPHQL=0 and a GraphQL pool below its reserve while REST core has room say no), else None."""
    try:
        if str(Path(__file__).resolve().parent.parent) not in sys.path:
            sys.path.append(str(Path(__file__).resolve().parent.parent))
        import gh_graphql  # noqa: PLC0415
    except ImportError:
        return None
    return gh_graphql if gh_graphql.route_ok() else None


def _gq_runner(argv: list[str]) -> tuple[int | None, str, str]:
    return _gh(argv[1:])          # through _gh: its timeout, its Actions-off hook, the tests' stubs


RUN_ROW = "databaseId,status,conclusion,createdAt"


def _newest_since(runs: list[dict], since: float) -> dict | None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since - 30))
    return max((r for r in runs if r.get("createdAt", "") >= stamp), key = lambda r: r["createdAt"], default = None)


def _rest_latest_run(branch: str, since: float) -> dict | None:
    return _newest_since(_gh_json(["run", "list", "-R", HOST_REPO, "-b", branch, "-L", "10", "--json", RUN_ROW]) or [], since)


def latest_run(branch: str, since: float) -> dict | None:
    """The newest run on `branch` created since the push. GraphQL first: the runs on the branch's head commit
    (each push here is a new commit, so a run since the push is on the head), from GraphQL's points instead of
    REST core; no such run there (none started yet, an unreadable ref) asks REST's full branch list as before."""
    gq = _gq()
    if gq is not None:
        try:
            run = _newest_since(gq.run_list(HOST_REPO, RUN_ROW, branch = branch, limit = 10, runner = _gq_runner), since)
            if run:
                return run
        except gq.GraphQLError:
            pass
    return _rest_latest_run(branch, since)


def branch_runs(branches: list[str]) -> dict[str, list[dict]]:
    """The rows latest_run would get from GraphQL for each of `branches`, in one query instead of one each (12-23: 24 live
    runs were 24 queries a tick, a fifth of the host's GraphQL calls). A branch without an answer is left out."""
    gq = _gq() if branches else None
    if gq is None:
        return {}
    try:
        return gq.run_lists(HOST_REPO, RUN_ROW, branches, limit = 10, runner = _gq_runner)
    except gq.GraphQLError:
        return {}


def _run_view_jobs(run_id) -> list[dict] | None:
    """`gh run view --json jobs` jobs: from GraphQL for a run latest_run found there in this process, else REST."""
    gq = _gq()
    if gq is not None:
        try:
            return gq.run_jobs(HOST_REPO, run_id, runner = _gq_runner)
        except (gq.GraphQLError, ValueError, TypeError):
            pass
    got = _gh_json(["run", "view", str(run_id), "-R", HOST_REPO, "--json", "jobs"])
    return got.get("jobs") if got else None


def run_jobs(run_id) -> list[dict] | None:
    return _run_view_jobs(run_id)


def gpu_steps_ran(run_id) -> bool | None:
    all_jobs = _run_view_jobs(run_id)
    if all_jobs is None:
        return None
    # The suites job stays green when only the GPU job is evicted, so judge the GPU job alone.
    gpu = [j for j in all_jobs if "GPU" in (j.get("name") or "")] or all_jobs
    return any(s.get("conclusion") in ("success", "failure") for j in gpu for s in j.get("steps") or [])


# What a workflow of this toolkit runs to judge; one that runs none of it is "custom" and has no verdict to read.
_JUDGE = re.compile(r"\b(?:announce|batch_summary|differential)\.py\b")
# announce.py's and batch_summary.py's annotations, `q1 (PR 5): ` only from the latter.
_VERDICT = re.compile(r"(?:(?P<label>q\d+) \(PR [^)]*\): )?(?P<diag>informational run, verdict )?"
                      r"(?P<v>CONFIRMED|FIX_INCOMPLETE|NO_REGRESSION|REGRESSION|VOID|INCONCLUSIVE|MISSING)"
                      r"(?: judges nothing)? - (?P<why>.*)", re.S)
_NO_FILE = re.compile(r"(?:no|invalid) verdict\.json under ")
NO_VERDICT = "no verdict"
VERDICT_RANK = (NO_VERDICT, "INCONCLUSIVE", "VOID", "REGRESSION", "FIX_INCOMPLETE", "CONFIRMED", "NO_REGRESSION")
VERDICT_TRIES = 3
VERDICTS_MAX = 25     # runs per query: 5 points


def run_annotations(run_ids: list) -> dict[int, list[tuple[str, str, str]]]:
    """{run id: its (job name, title, message) annotations}, one GraphQL query per VERDICTS_MAX runs. A run without a
    sure answer is left out."""
    gq, out = _gq() if run_ids else None, {}
    for i in range(0, len(run_ids) if gq else 0, VERDICTS_MAX):
        part = {f"r{n}": x for n, x in enumerate(run_ids[i:i + VERDICTS_MAX])}
        q = ("query { rateLimit { cost remaining resetAt } "
             + " ".join(f'{a}: resource(url: "https://github.com/{HOST_REPO}/actions/runs/{int(x)}") {{ ...R }}' for a, x in part.items())
             + " } fragment R on UniformResourceLocatable { ... on WorkflowRun { databaseId checkSuite { checkRuns(first: 20) "
               "{ nodes { name annotations(first: 30) { nodes { title message } } } } } } }")
        try:
            d = gq.query(q, runner = _gq_runner, nulls = True)
            for a, x in part.items():
                w = d.get(a) or {}
                if w.get("databaseId") == int(x) and w.get("checkSuite") and not gq._null_node(w):
                    out[x] = [(j.get("name") or "", n.get("title") or "", n.get("message") or "")
                              for j in w["checkSuite"]["checkRuns"]["nodes"] for n in j["annotations"]["nodes"]]
        except (gq.GraphQLError, AttributeError, KeyError, TypeError):
            continue
    return out


def verdict_of(notes: list[tuple[str, str, str]], label: str | None = None) -> tuple[str, str]:
    """(verdict, one-line reason) of a run from its annotations, the worst one first when it has several (targets of a
    pack, a GPU and a suites job). `label` (q1, q2, ...): only that target's of a pack. Pure."""
    got = []
    # A batch job announces each target twice: its own step, then the summary, which names the target.
    named = {job for job, _, msg in notes if (m := _VERDICT.match(msg)) and m["label"]}
    for job, title, msg in notes:
        m, own = _VERDICT.match(msg), re.match(r"\[(q\d+)\] ", job)
        if m:
            v = NO_VERDICT if m["v"] == "MISSING" else m["v"]
            why, of = m["why"].split(". This run produced no answer;")[0], m["label"] or (own and own[1])
            diag = bool(m["diag"]) or title.endswith(": DIAGNOSTIC")
        elif _NO_FILE.match(msg):
            v, why, of, diag = NO_VERDICT, msg.split(": ", 1)[-1], own and own[1], False
        else:
            continue
        if (of == label) if label else (of or job not in named):
            got.append((VERDICT_RANK.index(v), v + (" (diagnostic run)" if diag else ""),
                        (f"{of}: " if of and label is None else "") + " ".join(why.split())[:300]))
    if not got:
        return NO_VERDICT, "the run ended without one"
    got = sorted(set(got), key = lambda x: x[0])
    return got[0][1], got[0][2] + (f" [also {', '.join(v for _, v, _ in got[1:5])}]" if got[1:] else "")


def verdict_text(t: dict) -> str:
    """`INCONCLUSIVE: <reason>` for a finished run, "" for a ticket without a run or from before verdicts were read."""
    if t.get("verdict"):
        return t["verdict"] + (f": {t['verdict_why']}" if t.get("verdict_why") else "")
    return "verdict not read yet" if t.get("ended_at") and t.get("run_id") and t["state"] == "done" else ""


def read_verdicts(tickets: list[dict], now: float | None = None) -> None:
    """Puts the verdict on every ticket whose run has just ended (`ended_at`), one query for all of them. A run is read
    once; one GitHub did not answer for is asked again by the next ticks, VERDICT_TRIES in all. A cancelled run and a
    custom workflow are not asked for. The members of a pack get their own target's verdict from the pack's run."""
    now = time.time() if now is None else now
    new = [t for t in tickets if t["state"] == "done" and t.get("run_id") and not t.get("verdict") and not t.get("pack_id")
           and now - float(t.get("ended_at") or 0) < 86400]
    ask = [t for t in new if t.get("judged") is not False and t.get("conclusion") not in ("cancelled", "evicted")]
    notes = run_annotations([t["run_id"] for t in ask])
    for t in new:
        mine = [(m, f"q{k}") for k, i in enumerate(t.get("members") or [], 1) for m in tickets if m["id"] == i]
        fixed = None
        if t.get("conclusion") in ("cancelled", "evicted"):
            fixed = NO_VERDICT, "the run was cancelled"
        elif t.get("judged") is False:
            fixed = NO_VERDICT, "custom workflow"
        elif t["run_id"] not in notes:
            t["verdict_tries"] = t.get("verdict_tries", 0) + 1
            if t["verdict_tries"] < VERDICT_TRIES:
                continue
            fixed = "verdict not read", "GitHub did not answer; open the run"
        for x, label in [(t, None), *mine]:
            x["verdict"], x["verdict_why"] = fixed or verdict_of(notes[t["run_id"]], label)
            log_end(x, t)


EVENTS_MAX_B = 5_000_000


def log_end(t: dict, run: dict) -> None:
    """One JSON line per finished ticket in the queue dir's events.log; `run` is the ticket that was pushed (its pack)."""
    result = (run.get("member_conclusions") or {}).get(t["id"], run.get("conclusion"))
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "done", "id": t["id"], "branch": t.get("branch"),
           "user": t.get("user"), "mode": t.get("mode"), "run": run.get("run_id"), "result": result,
           "verdict": t["verdict"], "why": t["verdict_why"]}
    try:
        p = queue_dir() / "events.log"
        if p.exists() and p.stat().st_size > EVENTS_MAX_B:
            os.replace(p, p.with_name("events.log.1"))
        fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
        with os.fdopen(fd, "a", encoding = "utf-8") as fh:
            if os.fstat(fd).st_uid == os.getuid():
                os.fchmod(fd, 0o666)       # every user's tick writes here
            fh.write(json.dumps(rec) + "\n")
    except (OSError, QueueUnavailable):
        pass    # history only


def _push_failed(ticket: dict, why: str) -> bool:
    ticket["push_failures"] = ticket.get("push_failures", 0) + 1
    ticket["last_error"] = why[-300:]
    if ticket["push_failures"] >= MAX_PUSH_FAILURES or not Path(ticket["dir"]).is_dir():
        ticket["state"], ticket["conclusion"] = "done", "push_failed"
        ticket["ended_at"] = time.time()   # `status` lists it for FAILED_SHOW_S
    print(f"push failed for {ticket['branch']}: {why[-300:]}")
    return False


def _push_refused(ticket: dict, why: str) -> bool:
    """Nothing to test: finished at once (a retry would push the same nothing), and said on stderr."""
    ticket["state"], ticket["conclusion"], ticket["last_error"] = "done", "push_refused", why[-600:]
    ticket["ended_at"] = time.time()
    print(f"REFUSED {ticket['branch']}: {why}", file = sys.stderr)
    return False


# Toolkit paths a workflow names: `amd_ci/probes/x.py`, PowerShell's `amd_ci\lib\gate.py`, the --patch file.
_TOOLKIT_REF = re.compile(r"amd_ci/[A-Za-z0-9_.+/-]+\.(?:py|ps1|sh|diff|patch)\b")
_PATCH_REF = re.compile(r'^\s*PATCH_FILE:\s*"([^"]+)"', re.M)
# differential.py's --probe / --criteria, which may name a branch file outside amd_ci/ (`criteria/x.py`: a run once
# died at `No such file`); relative to the branch root, or to $GITHUB_WORKSPACE / $env:GITHUB_WORKSPACE.
_ARG_REF = re.compile(r'--(?:probe|criteria)\s+"?(?:\$\{?(?:env:)?GITHUB_WORKSPACE\}?/)?([A-Za-z0-9_.][A-Za-z0-9_./+-]*\.py)\b')


def workflow_refs(texts: list[str]) -> set[str]:
    """Repo-relative files the workflows run from the branch itself (probe, criteria, lib, patch)."""
    out: set[str] = set()
    for text in texts:
        # YAML comment lines name no file a step runs (a note about a file the branch lacks is no reason to refuse)
        text = "\n".join(ln for ln in text.replace("\\", "/").splitlines() if not ln.lstrip().startswith("#"))
        out.update(_TOOLKIT_REF.findall(text))
        out.update(m for m in _ARG_REF.findall(text) if not m.startswith("../"))
        out.update(m for m in _PATCH_REF.findall(text) if m.strip())
    return out


def nothing_to_test(files: set[str], texts: list[str]) -> str | None:
    """Why a commit holding `files` (repo-relative, `/`) would test nothing, else None.

    A branch without a workflow starts no run; one whose workflow names a probe, criteria or patch the
    commit lacks starts a run that dies at that step. Both used to be pushed (an interrupted `git init`
    left an empty repo the next submit committed --allow-empty, so five branches ran nothing)."""
    if not any(f.startswith(".github/workflows/") and f.endswith((".yml", ".yaml")) for f in files):
        return "the commit carries no .github/workflows/*.yml, so pushing it starts no run"
    missing = sorted(workflow_refs(texts) - files)
    if missing:
        return ("the workflow runs " + ", ".join(missing) + ", which the commit does not carry "
                "(not in the dir, or ignored by git)")
    return None


def check_dir(d: Path) -> str | None:
    """nothing_to_test() for a dir on disk, before it is queued, then the harness problems a hand-written or
    generated workflow can carry past scaffold.py (workflow_problems)."""
    wfs = sorted((d / ".github" / "workflows").glob("*.y*ml"))
    files = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and ".git" not in p.relative_to(d).parts}
    texts = [p.read_text(encoding = "utf-8") for p in wfs]
    return nothing_to_test(files, texts) or old_toolkit(d, texts) or workflow_problems(d, texts)


def old_toolkit(d: Path, texts: list[str]) -> str | None:
    """Files of this toolkit the branch carries in a version that names no failed gate, or (diffusion) runs the head
    arm after a base that rendered nothing. A dir copied from an older one keeps them: all 20 "a gate failed" results
    of 12-24 came from such copies, up to 21 h after the text was fixed here. A file that is not ours is left alone."""
    root = Path(__file__).resolve().parents[1]
    diffusion = re.search(r"diffusion_bench/amd/criteria_(?:no_regression|differential)\.py", "\n".join(texts).replace("\\", "/"))
    marks = [("amd_ci/lib/differential.py", "def _decide(", "stop_before_head" if diffusion else "def failed_gates(")]
    if diffusion:
        marks += [("diffusion_bench/amd/criteria_common.py", "def host_gates(", "def stop_before_head("),
                  (diffusion.group(0), "CC.host_gates(", "stop_before_head")]
    old = []
    for f, ours, new in marks:
        try:
            has, now = ((p / f).read_text(encoding = "utf-8") for p in (d, root))
        except (OSError, ValueError):
            continue
        if ours in has and new not in has and new in now:
            old.append(f)
    if not old:
        return None
    return ("it carries an older copy of " + ", ".join(old) + ", whose result would not name the gate that failed"
            + (" and which runs the head arm even when base rendered nothing" if diffusion else "")
            + ". Refresh and submit again: " + " && ".join(f"cp {shlex.quote(str(root / f))} {shlex.quote(str(d / f))}" for f in old))


# From the start of the token naming differential.py, opening quote included: PowerShell workflows call
# `& $env:AMD_CI_PY "$env:GITHUB_WORKSPACE\amd_ci\lib\differential.py" ...`, and a match starting inside that
# quoted path left an unpaired `"` that shlex refused, which used to skip the check (scan 12-15: 3 Windows
# runs ended INCONCLUSIVE on a --state-only base narrower than head that submit should have refused). No
# whitespace inside the token: bash's `"$AMD_CI_PY" amd_ci/lib/differential.py` must not start at the `"`
# that closes "$AMD_CI_PY".
_DIFF_CALL = re.compile(r"(?:\"[^\"\s]*|'[^'\s]*|[^\s\"']*)differential\.py\b[^\n]*"
                        r"diffusion_bench[/\\]amd[/\\]diffusion_probe\.py[^\n]*")
# `$env:GITHUB_WORKSPACE/`, `${GITHUB_WORKSPACE}/`, `$GITHUB_WORKSPACE/`: the branch root, which is `d` here.
_WS_PREFIX = re.compile(r"^\$(?:env:)?\{?GITHUB_WORKSPACE\}?/")


def _diffusion_cells(d: Path, tokens: list[str]) -> list:
    """The --spec file's cells (the branch's copy, else this toolkit's), [] when absent or unreadable."""
    if "--spec" not in tokens or tokens.index("--spec") + 1 >= len(tokens):
        return []
    spec = tokens[tokens.index("--spec") + 1]
    for cand in (d / spec, Path(__file__).resolve().parents[1] / spec):
        try:
            return json.loads(cand.read_text(encoding = "utf-8")).get("cells") or []
        except (OSError, ValueError, AttributeError):
            continue
    return []


def workflow_problems(d: Path, texts: list[str]) -> str | None:
    """Harness faults that make a run end INCONCLUSIVE / failed whatever the code does, for workflows that never
    went through scaffold.py (12-14: 51 of 55 harness failures came from a session's own generator):
      - lint_workflow E114: announce.py reads a directory no --out-dir of its job writes (30 runs);
      - the diffusion probe's --state-only base narrower than head (scaffold_diffusion.state_only_problem, 21 runs).
    Each check is skipped when its module is not shipped beside this toolkit."""
    root = Path(__file__).resolve().parents[1]
    try:
        import yaml  # noqa: PLC0415
        sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
        import lint_workflow  # noqa: PLC0415
        for t in texts:
            bad = lint_workflow.lint_announce(yaml.safe_load(t) or {})
            if bad:
                return f"E114 {bad[0][1]}: {bad[0][2]}"
    except ImportError:
        pass
    calls = [m.group(0) for t in texts for m in _DIFF_CALL.finditer(re.sub(r"[\\`][ \t]*\r?\n", " ", t))]
    if not calls:
        return None
    try:
        sys.path.insert(0, str(root / "diffusion_bench" / "amd"))
        import scaffold_diffusion  # noqa: PLC0415
    except Exception:  # noqa: BLE001  the diffusion kit is not shipped beside this toolkit
        return None
    for call in calls:
        try:
            # PowerShell's escape is the backtick, so a backslash there is only a path separator
            toks = [_WS_PREFIX.sub("", x) for x in shlex.split(call.replace("\\", "/"))]
        except ValueError as e:
            # fail closed: an unparsed call is an unchecked call, and the run it starts can end INCONCLUSIVE
            return (f"could not parse the differential.py call to check its --state-only cells ({e}); fix its "
                    f"quoting (paths in matching quotes): {call[:200]}")
        crit = next((toks[i + 1] for i, x in enumerate(toks[:-1]) if x == "--criteria"), "")
        mode = "differential" if "differential" in Path(crit).name else "regression"
        for cand in (d / crit, root / crit):
            try:
                m = re.search(r"(?m)^MODE\s*=\s*[\"'](\w+)[\"']", cand.read_text(encoding = "utf-8"))
            except OSError:
                continue
            if m:
                mode = m.group(1)
                break
        args = toks[toks.index("--") + 1:] if "--" in toks else []
        try:
            why = scaffold_diffusion.state_only_problem(args, _diffusion_cells(d, args), mode)
        except Exception:  # noqa: BLE001
            why = None
        if why:
            return why
    return None


def readmit(ticket: dict, d: Path) -> tuple[str | None, bool]:
    """Re-run submit's admission on a workflow edited after it was queued: (why it is refused, None when it is
    admitted; whether its lane changed). Admitted, the ticket takes the new traits in place, keeping `created`
    and so its place: same lane (mode, OS, group, scope, slots) and it is pushed now, else it waits in its new
    lane with its original age."""
    try:
        why = check_dir(d)
        if why:
            return why, False
        mode, osn = workflow_traits(d)
        group = workflow_group(d) if mode == "exclusive" else None
        scope = "workflow" if any(sc == "workflow" for _, sc in group_scopes(d)) else ("job" if group else None)
        by_os = slots_by_os(d, osn)
        gpu_jobs = group_jobs(d)
        est = ticket.get("est_min")
        if mode == "exclusive" and ticket.get("est_src") == "timeout" and not (d / "amd_ci_batch.json").is_file():
            est = float(gpu_lane_minutes(d))
            if est > EXCL_LONG_MIN and not ticket.get("long_ok"):
                return (f"the edited workflow may hold the GPU lane {est:.0f} min, over "
                        f"AMD_CI_QUEUE_EXCLUSIVE_LONG_MIN={EXCL_LONG_MIN:g}, and it was not submitted with --long"), False
    except SystemExit as e:
        return str(e), False
    moved = (mode, osn, group, scope, by_os) != (ticket.get("mode"), ticket.get("os"), ticket.get("group"),
                                                 ticket.get("group_scope"), _slot_counts(ticket))
    ticket.update(mode = mode, os = osn, group = group, group_scope = scope, slots_by_os = by_os,
                  slots = by_os.get(osn, 1), gpu_jobs = gpu_jobs, control_jobs = len(control_jobs(d)),
                  job_names = slot_job_names(d))
    if est is not None and mode == "exclusive":
        ticket.update(est_min = est, long = est > EXCL_LONG_MIN)
    if moved:
        ticket["pack_key"] = None
    return None, moved


class NotMine(Exception):
    """The ticket's branch dir is another user's and not reachable from this one (a 0700 home)."""


def push(ticket: dict) -> bool:
    d = Path(ticket["dir"])
    if ticket.get("user") not in (None, getpass.getuser()) and not os.access(d.parent, os.X_OK):
        # Unreachable is not deleted: only its owner's tick can push it, so it stays waiting for them.
        raise NotMine(str(d))
    if not d.is_dir():
        return _push_failed(ticket, f"{d} no longer exists")
    git = ["git", "-C", str(d)]

    def out(*a: str) -> str:
        return subprocess.run(git + list(a), check = True, capture_output = True, text = True, errors = "replace",
                              timeout = 120).stdout

    try:
        if not (d / ".git").exists():
            # captured: git's own message is the cause, and _push_failed() keeps it in last_error (12-15: three
            # tickets ended with only "returned non-zero exit status 1")
            subprocess.run(git + ["init", "-q"], check = True, timeout = 60, capture_output = True, text = True,
                           errors = "replace")
            subprocess.run(git + ["checkout", "-q", "-b", ticket["branch"]], check = True, timeout = 60,
                           capture_output = True, text = True, errors = "replace")
        # Always stage the dir as it is now. A dir with a .git (an earlier submit, or one interrupted
        # right after `git init`) used to get only `commit --allow-empty`: its edits never left the
        # machine and an interrupted init pushed an empty tree.
        subprocess.run(git + ["add", "-A"], check = True, timeout = 120, capture_output = True, text = True,
                       errors = "replace")
        has_head = subprocess.run(git + ["rev-parse", "-q", "--verify", "HEAD^{commit}"],
                                  capture_output = True, timeout = 60).returncode == 0
        staged = subprocess.run(git + ["diff", "--cached", "--quiet"], timeout = 120).returncode != 0
        files = set(out("ls-files", "-z").split("\0")) - {""}
        wf_files = [f for f in sorted(files) if f.startswith(".github/workflows/") and f.endswith((".yml", ".yaml"))]
        texts = [out("show", f":{f}") for f in wf_files]
        why = nothing_to_test(files, texts)
        if why:
            return _push_refused(ticket, f"{d}: {why}")
        ticket["judged"] = bool(_JUDGE.search("\n".join(texts)))
        for k in ("ended_at", "verdict", "verdict_why", "verdict_tries"):
            ticket.pop(k, None)
        expected = ticket.get("workflow_digest")
        if expected is not None:
            # its own name: `staged` above says whether the index differs from HEAD, and a dict here (always
            # truthy) used to turn an unchanged resubmit into a plain commit that git refused (nothing to commit)
            wf_now = {f: subprocess.run(git + ["show", f":{f}"], check = True, capture_output = True,
                                        timeout = 120).stdout for f in wf_files}
            if workflow_digest(wf_now) != expected:
                # Admission (exclusive or shared, its GPU job names, its slots) was decided on the workflow as
                # submitted; an edited one could be a grouped matrix the queue would have refused. So admission
                # is decided again on the edit (readmit), in place: refused only when submit would refuse it.
                why, moved = readmit(ticket, d)
                if why:
                    return _push_refused(ticket, f"{d}: the workflow changed after it was queued and the edit "
                                                 f"would not be admitted ({why}); fix it and resubmit")
                ticket["workflow_digest"] = workflow_digest(wf_now)
                ticket["readmitted"] = ticket.get("readmitted", 0) + 1
                if moved:
                    print(f"{ticket['branch']}: the workflow changed after it was queued; re-admitted in place as "
                          f"{ticket['mode']} {ticket['os']}, waiting in that lane with its original age")
                    return False
                print(f"{ticket['branch']}: the workflow changed after it was queued; re-admitted (same lane), pushing")
        if staged or not has_head:
            c = subprocess.run(git + ["commit", "-q", "-m", f"AMD CI {ticket['branch']}"], capture_output = True,
                               text = True, errors = "replace", timeout = 120)
            if c.returncode != 0:
                # only git's own index decides: a rerun commit when nothing is staged against HEAD (exit 0),
                # never a reading of hook output
                clean = has_head and subprocess.run(git + ["diff", "--cached", "--quiet"],
                                                    timeout = 120).returncode == 0
                if not clean:
                    raise subprocess.CalledProcessError(c.returncode, c.args, c.stdout, c.stderr)
                subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "Rerun from the AMD CI queue"],
                               check = True, timeout = 120)
        else:
            # Unchanged and already committed: still a new commit, since a HEAD that is already on the
            # remote would push nothing, start no run, and hold its slot until NO_RUN_H expires it.
            subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "Rerun from the AMD CI queue"],
                           check = True, timeout = 120)
        head = out("rev-parse", "HEAD").strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        why = str(getattr(e, "stderr", None) or "").strip()
        denied = "dubious ownership" in why or "permission denied" in why.lower() or isinstance(e, PermissionError)
        if denied and ticket.get("user") not in (None, getpass.getuser()):
            # Readable, but git refuses another user's repo, or this user may not write in its dir (12-22: `git init`
            # there, "Permission denied"). Counted as a failure, three such ticks ended a good ticket (8 on 12-22).
            raise NotMine(str(d))
        return _push_failed(ticket, str(e) + (f": {why}" if why else ""))
    remote, ref = ticket.get("remote", REMOTE), f"refs/heads/{ticket['branch']}"
    try:
        p = subprocess.run(git + ["push", "-q", remote, f"HEAD:{ref}"], capture_output = True, text = True, errors = "replace",
                           timeout = PUSH_TIMEOUT_S)
        rc, err = p.returncode, p.stderr.strip()
        if rc != 0:
            note_actions_off(err)
    except (subprocess.TimeoutExpired, OSError) as e:
        rc, err = None, str(e)
    if rc != 0:
        # The remote may have accepted the ref before the client gave up: ask it before calling this a failure,
        # or a fallback (the pack's members pushed one by one) runs the same work twice.
        landed = remote_ref(d, remote, ref)
        if landed == head:
            print(f"push of {ticket['branch']} reported {'a timeout' if rc is None else f'rc {rc}'}, "
                  f"but the remote has {head[:9]}: counted as pushed")
        elif landed is None and rc is None:
            # Unknown either way: keep it reserved as pushed; its run is found by branch, or NO_RUN_H ends it.
            ticket["provisional"] = True
            print(f"push of {ticket['branch']} timed out and the remote could not be read: held as pushed")
        elif rc is not None and landed and _stale_own_branch(ticket, err):
            # 12-13 amd-ci-pr23236: an earlier ticket's commit on the same throwaway amd-ci-* branch made a plain
            # push fail "remote contains work that you do not have locally". The branch is this queue's own, no
            # live ticket uses it, so the stale commit is replaced; the lease names the sha just read, so a push
            # that lands in between is never overwritten.
            f = subprocess.run(git + ["push", "-q", f"--force-with-lease={ref}:{landed}", remote, f"HEAD:{ref}"],
                               capture_output = True, text = True, errors = "replace", timeout = PUSH_TIMEOUT_S)
            if f.returncode != 0:
                note_actions_off(f.stderr)
                return _push_failed(ticket, f"{err}; then --force-with-lease: {f.stderr.strip()}")
            print(f"{ticket['branch']}: replaced a stale commit {landed[:9]} left by an earlier ticket on this branch")
        else:
            return _push_failed(ticket, err)
    ticket["pushes"] = ticket.get("pushes", 0) + 1
    ticket.pop("unreachable_since", None)
    ticket["state"], ticket["pushed_at"] = "pushed", time.time()
    ticket.pop("last_error", None)   # resolved: `status` must not keep showing an earlier failed push
    print(f"{time.strftime('%H:%M')} pushed {ticket['branch']} ({ticket['mode']}, {ticket['os']})")
    return True


_NON_FF = re.compile(r"non-fast-forward|fetch first|remote contains work that you do|\[rejected\]", re.I)


def _stale_own_branch(ticket: dict, err: str) -> bool:
    """A plain push refused as non-fast-forward on an amd-ci-* branch that no other live ticket of the queue owns:
    the remote commit is a finished earlier ticket's, safe to replace with a lease."""
    if not str(ticket.get("branch") or "").startswith("amd-ci-") or not _NON_FF.search(err or ""):
        return False
    try:
        with locked_state() as state:
            others = [t for t in state.get("tickets") or [] if t.get("branch") == ticket["branch"]
                      and t.get("id") != ticket.get("id") and t.get("state") in ("pushed", "running")]
    except QueueUnavailable:
        return False
    return not others


def remote_ref(d: Path, remote: str, ref: str) -> str | None:
    """The sha `ref` points at on `remote`, "" when it does not exist, None when the remote cannot be read."""
    try:
        p = subprocess.run(["git", "-C", str(d), "ls-remote", remote, ref], capture_output = True, text = True, errors = "replace",
                           timeout = GH_TIMEOUT_S)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if p.returncode != 0:
        return None
    line = next((ln for ln in p.stdout.splitlines() if ln.endswith("\t" + ref)), "")
    return line.split("\t", 1)[0] if line else ""


def workflow_digest(sources: dict[str, bytes]) -> str:
    """sha256 over (repo-relative path, bytes) of the workflow files, as admitted and as staged."""
    import hashlib  # noqa: PLC0415
    h = hashlib.sha256()
    for name in sorted(sources):
        h.update(json.dumps(name).encode() + b"\0" + sources[name] + b"\0")
    return h.hexdigest()


def dir_workflow_digest(d: Path) -> str:
    wf = d / ".github" / "workflows"
    paths = sorted({*wf.glob("*.yml"), *wf.glob("*.yaml")})
    return workflow_digest({p.relative_to(d).as_posix(): p.read_bytes() for p in paths})


SCAFFOLD = Path(__file__).resolve().parent / "scaffold.py"


def tree_digest(root: Path) -> str:
    """sha256 over (relative path, exec bit, bytes) of every file, .git and caches excluded."""
    import hashlib  # noqa: PLC0415
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if rel.parts[0] == ".git" or "__pycache__" in rel.parts or p.suffix == ".pyc":
            continue
        if p.is_symlink():   # before is_dir(): a symlinked dir is pushed as a link, never packed as one
            raise ValueError(f"symlink {rel}")
        if p.is_dir():
            continue
        h.update(json.dumps([rel.as_posix(), os.access(p, os.X_OK)]).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _target_json(m: dict) -> dict:
    t = dict(m["spec"]["targets"][0])
    if t.get("patch"):
        t["patch"] = str(Path(m["dir"]) / t["patch"])
    return t


def regenerates_exactly(m: dict) -> bool:
    """True when the member's dir is byte for byte what this toolkit's scaffold.py makes from its own
    manifest: then packing changes only the target list (never its payload, toolkit or flags)."""
    import tempfile  # noqa: PLC0415
    try:
        with tempfile.TemporaryDirectory() as td:
            batch = Path(td) / "t.json"
            batch.write_text(json.dumps([_target_json(m)]), encoding = "utf-8")
            out = Path(td) / "out"
            ov = _overlay(member_extras(Path(m["dir"]), m.get("spec")), Path(td))
            p = subprocess.run([sys.executable, str(SCAFFOLD), "--batch", str(batch), "--out", str(out),
                                "--branch", m["branch"], *m["spec"].get("globals_argv", []), *ov, "--linux-only"],
                               capture_output = True, text = True, timeout = 300)
            return p.returncode == 0 and tree_digest(out) == tree_digest(Path(m["dir"]))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return False


TOOLKIT = Path(__file__).resolve().parent


def _toolkit_files() -> dict[str, Path]:
    return {p.relative_to(TOOLKIT).as_posix(): p for p in TOOLKIT.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


def member_extras(d: Path, spec: dict | None) -> dict[str, Path]:
    """Files under the dir's amd_ci/ that this toolkit does not ship (a repo-local probe, criteria, helper or
    data file), keyed by their path relative to amd_ci/; the targets' own patches are left out (scaffold.py
    copies those itself)."""
    root = d / "amd_ci"
    if not root.is_dir():
        return {}
    shipped = _toolkit_files()
    own = {str(t.get("patch"))[len("amd_ci/"):] for t in (spec or {}).get("targets") or []
           if str(t.get("patch") or "").startswith("amd_ci/")}
    return {rel: p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
            and (rel := p.relative_to(root).as_posix()) not in shipped and rel not in own}


def edited_toolkit_files(d: Path) -> list[str]:
    """amd_ci/ files this toolkit ships whose bytes in the dir differ (an edit, or another toolkit version):
    such a dir never regenerates exactly, so it is not packable."""
    root = d / "amd_ci"
    out = []
    for rel, src in _toolkit_files().items():
        p = root / rel
        try:
            if p.is_file() and p.read_bytes() != src.read_bytes():
                out.append(f"amd_ci/{rel}")
        except OSError:
            out.append(f"amd_ci/{rel}")
    return sorted(out)


def _overlay(extras: dict[str, Path], where: Path) -> list[str]:
    """Copy `extras` into a fresh overlay dir under `where`; the scaffold.py argv that applies it."""
    if not extras:
        return []
    import shutil  # noqa: PLC0415
    ov = where / "overlay"
    for rel, src in extras.items():
        (ov / rel).parent.mkdir(parents = True, exist_ok = True)
        shutil.copy2(src, ov / rel)
    return ["--overlay", str(ov)]


def merged_extras(members: list[dict]) -> tuple[dict[str, Path] | None, str]:
    """Every member's extra files, or (None, why) when two members carry different bytes at one path."""
    out: dict[str, Path] = {}
    for m in members:
        for rel, p in member_extras(Path(m["dir"]), m.get("spec")).items():
            if rel in out and out[rel].read_bytes() != p.read_bytes():
                return None, f"amd_ci/{rel} differs between {Path(out[rel]).parents[0]} and {m['branch']}"
            out.setdefault(rel, p)
    return out, ""


def pack_blockers(d: Path, spec: dict | None, mode: str, want_pack: bool = True, long_t: bool = False) -> list[str]:
    """Why a submitted ticket can never be folded into a pack ([] = packable). Printed by submit."""
    if not want_pack:
        return ["submitted with --no-pack"]
    if not AUTOPACK:
        return ["AMD_CI_QUEUE_AUTOPACK=0 on this host"]
    if mode != "exclusive":
        return ["shared ticket (packing folds exclusive GPU jobs only)"]
    if spec is None:
        return ["hand-written workflow (no scaffold.py amd_ci_batch.json manifest to regenerate it from)"]
    why = []
    if spec.get("os") == "windows":
        why.append("Windows: the Windows template has no single-job batch, so a pack would be one GPU job per "
                   "target in one group (no install saved, unordered jobs refused)")
    if len(spec.get("targets") or []) != 1:
        why.append(f"already a batch of {len(spec.get('targets') or [])} targets")
    if spec.get("mode") not in (None, "exclusive"):
        why.append(f"scaffolded as {spec.get('mode')}")
    if long_t:
        why.append(f"--long / over {EXCL_LONG_MIN:g} min (a pack's members sum to at most that)")
    edited = edited_toolkit_files(d)
    if edited:
        why.append(f"{', '.join(edited[:3])}{' ...' if len(edited) > 3 else ''} differ(s) from this toolkit's copy "
                   f"(edited, or scaffolded by another toolkit version), so the dir would not regenerate exactly")
    return why


def make_pack(members: list[dict]) -> dict | None:
    """Scaffold ONE branch holding every member's target (scaffold.py --batch: one gpu_batch job, one
    group slot) beside the first member's dir. Only members whose dir regenerates exactly (unchanged
    since scaffolding, same toolkit) qualify; otherwise None and the members are pushed one by one."""
    bad = [m["branch"] for m in members if not regenerates_exactly(m)]
    if bad:
        print(f"not packing: {', '.join(bad)} changed since scaffolding (or another toolkit); pushing one by one")
        return None
    extras, clash = merged_extras(members)
    if extras is None:
        print(f"not packing: {clash}; pushing one by one")
        return None
    pid = uuid.uuid4().hex[:8]
    branch = f"amd-ci-pack-{pid}"
    out = Path(members[0]["dir"]).parent / branch
    targets = []
    for k, m in enumerate(members, 1):
        t = _target_json(m)
        t["label"] = f"q{k}"
        targets.append(t)
    import tempfile  # noqa: PLC0415
    try:
        out.mkdir(parents = True, exist_ok = False)
        # The scaffold input names local absolute paths (patch files): it stays OUTSIDE the dir `git add -A` commits.
        with tempfile.TemporaryDirectory(dir = out.parent) as scratch:
            batch_file = Path(scratch) / "pack_targets.json"
            batch_file.write_text(json.dumps(targets, indent = 1), encoding = "utf-8")
            p = subprocess.run([sys.executable, str(SCAFFOLD), "--batch", str(batch_file), "--out", str(out),
                                "--branch", branch, *members[0]["spec"].get("globals_argv", []),
                                *_overlay(extras, Path(scratch)), "--linux-only"],
                               capture_output = True, text = True, timeout = 300)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"packing failed ({e}); pushing one by one")
        return None
    if p.returncode != 0 or check_dir(out):
        print(f"packing failed (scaffold rc {p.returncode}): {(p.stdout + p.stderr)[-400:]}; pushing one by one")
        return None
    try:
        gpu_jobs = group_jobs(out)
    except SystemExit as e:
        print(f"packing failed ({e}); pushing one by one")
        return None
    return {"id": uuid.uuid4().hex[:10], "dir": str(out), "branch": branch, "remote": members[0].get("remote", REMOTE),
            "mode": "exclusive", "os": members[0]["os"], "group": members[0].get("group"),
            "slots": 1, "state": "waiting", "created": min(m["created"] for m in members),
            "priority": min(m.get("priority", 0) for m in members), "gpu_jobs": gpu_jobs,
            "workflow_digest": dir_workflow_digest(out),
            "user": members[0].get("user"), "attempts": 0, "members": [m["id"] for m in members],
            **({"est_min": round(sum(map(pack_minutes, members)), 1)} if any(map(pack_minutes, members)) else {})}


def sync_packed(tickets: list[dict]) -> None:
    """Members follow their pack ticket: done with its conclusion and run, or back to waiting (and
    never packed again) when the pack could not be pushed or vanished."""
    by_id = {t["id"]: t for t in tickets}
    for t in tickets:
        if t["state"] != "packed":
            continue
        pack = by_id.get(t.get("pack_id"))
        if pack is None or (pack["state"] == "done" and pack.get("conclusion") in ("push_failed", "push_refused", "no_run")):
            t["state"], t["pack_key"] = "waiting", None
            continue
        t["run_id"] = pack.get("run_id")
        if pack["state"] == "done":
            # The member's own targets decide it; the pack's run conclusion is kept beside it.
            t["state"], t["pack_conclusion"] = "done", pack.get("conclusion")
            if pack.get("ended_at"):
                t["ended_at"] = pack["ended_at"]
            t["conclusion"] = (pack.get("member_conclusions") or {}).get(t["id"], pack.get("conclusion"))


def dispatch(tickets: list[dict], max_shared: int | dict | None = None, push_fn = None, pack_fn = None,
             persist = None) -> None:
    """Push what plan() picks. A failed push gives up its slot in the same pass (the next waiter
    is tried), so one bad ticket never blocks the queue behind it; after MAX_PUSH_FAILURES (or a
    missing dir) it is finished as `push_failed`. An exclusive pick with packable waiting mates is
    pushed as one pack ticket (make_pack) instead."""
    push_fn = push_fn or push
    pack_fn = pack_fn or make_pack
    by_id = {t["id"]: t for t in tickets}
    failed: set[str] = set()
    kept: set[str] = set()      # shared tickets only their owner's tick can push: their slots count as taken
    for _ in range(len(tickets) + 1):
        retry = False
        for tid in plan([dict(t, state = "pushed", finished = None) if t["id"] in kept else t
                         for t in tickets if t["id"] not in failed], max_shared,
                        passed = [t for t in tickets if t["id"] in failed]):
            mates = pack_mates(by_id[tid], tickets) if by_id[tid]["mode"] == "exclusive" else []
            if mates:
                members = [by_id[tid]] + mates
                pack = pack_fn(members)
                pushed = False
                if pack:
                    # Reserved on disk BEFORE the push: an interruption after the remote accepted the branch
                    # leaves a tracked `pushed` pack (its run is found by branch), never an untracked one.
                    tickets.append(pack)
                    by_id[pack["id"]] = pack
                    pack.update(state = "pushed", pushed_at = time.time(), provisional = True)
                    for m in members:
                        m["state"], m["pack_id"] = "packed", pack["id"]
                    if persist:
                        persist(tickets)
                    pack["state"] = "waiting"
                    pack.pop("provisional", None)
                    try:
                        pushed = push_fn(pack)
                    except NotMine:
                        pushed = False
                if pushed:
                    print(f"packed {', '.join(m['branch'] for m in members)} into {pack['branch']}")
                    continue
                if pack:
                    # Kept, finished: the provisional reservation is already on disk, and a ticket removed here
                    # would be read back from there by _save() as a live `pushed` pack holding the group.
                    pack.update(state = "done", conclusion = pack.get("conclusion") or "push_failed")
                    pack.pop("provisional", None)
                for m in members:
                    m["state"], m["pack_key"] = "waiting", None   # pushed one by one from here on
                    m.pop("pack_id", None)
                if persist:
                    persist(tickets)
            try:
                ok = push_fn(by_id[tid])
            except NotMine:
                ok = False   # skipped this pass, not counted against it
                if hold_lane(by_id[tid], tickets, failed) and by_id[tid]["mode"] == "shared":
                    kept.add(tid)
                    retry = True
                    continue
            if not ok:
                failed.add(tid)
                retry = True
        if not retry:
            break


def hold_lane(t: dict, tickets: list[dict], failed: set[str], now: float | None = None) -> bool:
    """`t` is another user's ticket this tick cannot reach. An exclusive one keeps its GPU lane for its owner's
    tick for NOTMINE_HOLD_S after the first miss: every waiting exclusive ticket of that group sits out this pass
    (added to `failed`), so this tick never pushes past the round robin / long_deferred head. After that (its
    owner's driver is gone) it is skipped and the next waiter goes. A shared ticket is skipped, unless keeps_slots():
    then dispatch() leaves its slots free. True when held."""
    now = time.time() if now is None else now
    first = float(t.setdefault("unreachable_since", now))
    if t.get("mode") == "shared" and keeps_slots(t, now):
        print(f"{t.get('branch', t['id'])} ({owner(t)}): its {t['os']} slots are free and stay so for its owner's tick")
        return True
    if t.get("mode") != "exclusive" or now - first >= NOTMINE_HOLD_S:
        return False
    if driver_alive(t) is False:
        # Its owner's --no-wait driver is gone: nobody will push it soon, so the lane goes to the next waiter now
        # (it keeps its place for its owner's next tick / wait).
        print(f"{t.get('branch', t['id'])} ({owner(t)}) heads lane {_group(t)} but is unreachable from this user and "
              f"its owner's driver (pid {(t.get('driver') or {}).get('pid')}) has exited; not holding the lane")
        return False
    g = _group(t)
    failed.update(w["id"] for w in tickets if w["state"] == "waiting" and w.get("mode") == "exclusive" and _group(w) == g)
    print(f"{t.get('branch', t['id'])} ({owner(t)}) heads lane {g} but its dir is not reachable from this user; holding the lane "
          f"for its owner's tick ({(now - first) / 60:.0f} of {NOTMINE_HOLD_S / 60:g} min)")
    return True


def expire(tickets: list[dict], now: float | None = None) -> list[str]:
    """Finish orphans in place: a waiting ticket older than MAX_WAIT_H (`expired`, its session is long
    gone and a late push would only queue stale work), and a pushed ticket with no run NO_RUN_H after
    its push (`no_run`, else it holds the exclusive slot forever). Returns their branches."""
    now = time.time() if now is None else now
    out = []
    for t in tickets:
        if t["state"] == "waiting" and now - t.get("created", now) > MAX_WAIT_H * 3600:
            t["state"], t["conclusion"] = "done", "expired"
        elif t["state"] == "pushed" and not t.get("run_id") and now - t.get("pushed_at", now) > NO_RUN_H * 3600:
            t["state"], t["conclusion"] = "done", "no_run"
        else:
            continue
        out.append(t["branch"])
    return out


def requeue_unstarted(tickets: list[dict], since: float) -> list[str]:
    """Pushed tickets with no run, pushed after `since` - a margin: with Actions off their push started nothing,
    so they go back to the front of the queue instead of holding a slot until NO_RUN_H. Returns branches."""
    out = []
    for t in tickets:
        if t["state"] == "pushed" and not t.get("run_id") and t.get("pushed_at", 0) >= since - 3600:
            t["state"], t["priority"] = "waiting", -1
            t.pop("provisional", None)
            out.append(t["branch"])
    return out


# A run read this recently is not read again: every waiter ticks each POLL_S on its own clock, so 20 waiters read
# every live run 20 times per POLL_S (~1,100 GitHub calls an hour, 12-22). Pushing is never held back by it.
FRESH_S = float(os.environ.get("AMD_CI_QUEUE_FRESH_S") or 0.8 * POLL_S)


def _fresh(t: dict, now: float) -> bool:
    """`t`'s run was read less than FRESH_S ago by some tick, and has not been pushed since."""
    at = float(t.get("read_at") or 0)
    return at > float(t.get("pushed_at") or 0) and 0 <= now - at < FRESH_S


def tick(max_shared: int | dict | None = None, probe = None) -> None:
    with tick_lock() as mine:
        if not mine:
            return   # another session is ticking; it advances every ticket
        with locked_state() as state:
            tickets = json.loads(json.dumps(state["tickets"]))
            was_off, probed, cancels = unavailable(state), float(state.get("probe_ok_at") or 0), state.get("cancel_pending")
            holds = {"holds": json.loads(json.dumps(state.get("holds") or {}))}
        note_measured(holds, tickets)
        del _ACTIONS_OFF_SEEN[:]
        now = time.time()
        live = [t for t in tickets if t["state"] in ("pushed", "running")]
        if live and not was_off and not cancels and all(_fresh(t, now) for t in live) \
                and not any(t["state"] == "waiting" for t in tickets):
            return   # nothing to push, and another waiter's tick has just read every run
        if probe is None and not was_off and 0 <= now - probed < FRESH_S:
            ok, why = True, ""     # another tick's probe has just listed runs; a push that meets "off" still says so
        else:
            ok, why = (probe or probe_actions)()
            if ok:
                with locked_state() as state:
                    state["probe_ok_at"] = now
        if ok is False or (ok is None and was_off):
            # Off, or still unknown while known to be off: no push (each would hold a slot and start nothing).
            reason = why if ok is False else was_off.get("reason", "")
            with locked_state() as state:
                mark_unavailable(state, reason)
                since = state["unavailable"]["since"]
            if not was_off:
                print(f"push_queue: Actions is off on {HOST_REPO} ({reason}); the queue stops pushing", file = sys.stderr)
            for b in requeue_unstarted(tickets, since):
                print(f"requeued {b}: pushed while Actions was off, so no run will start")
            _save(tickets)
            return
        if ok and was_off:
            with locked_state() as state:
                clear_unavailable(state)
            print(f"push_queue: Actions answers again on {HOST_REPO}; the queue resumes")
        retry_cancels()
        live = [t for t in tickets if t["state"] in ("pushed", "running")]
        due = {t["id"] for t in live if not _fresh(t, now)}
        # The query for the due runs reads the other shared ones at no extra cost, so all come due together again and not
        # each in a query of its own. An exclusive one waits for its turn: its jobs are a further read.
        live = [t for t in live if t["id"] in due or (due and t.get("mode") != "exclusive")]
        rows = branch_runs([t["branch"] for t in live])
        short = any(t["state"] == "waiting" and t.get("mode") == "shared" for t in tickets)
        for t in live:
            b, since = t["branch"], t["pushed_at"]
            if t["id"] in due or _newest_since(rows.get(b) or [], since):
                # An answer without a run since the push goes to REST's full branch list, as in latest_run.
                run = (_newest_since(rows[b], since) or _rest_latest_run(b, since)) if b in rows else latest_run(b, since)
                exclusive = t.get("mode") == "exclusive"
                cancelled = bool(run) and run.get("status") == "completed" and run.get("conclusion") == "cancelled"
                jobs = run_jobs(run["databaseId"]) if run and exclusive else None
                if exclusive and cancelled and not jobs:
                    jobs = run_jobs(run["databaseId"])   # retried through the same declared-name matching
                ran = gpu_steps_ran(run["databaseId"]) if cancelled and not exclusive else None
                apply_run(t, run, ran, jobs)
                if t["state"] == "done":
                    t["ended_at"] = time.time()
                if run:
                    t["read_at"] = time.time()
                    # Only while something waits for a slot: a job listing is one more read. The last slot ends with
                    # the run, unless jobs that hold none (hosted runners) go on: then it is looked up now and then,
                    # as is a run that waits for such a job, before (no slot held for it) and after its GPU job starts.
                    live_shared = short and not exclusive and t["state"] in ("pushed", "running")
                    held = sum(_held_slots(t).values()) if live_shared else 0
                    late = now - float(t.get("pushed_at") or 0) >= HOSTED_WAIT_S
                    waits = live_shared and t.get("run_id") and (t.get("finished") or {}).get("waits") == t["run_id"]
                    other = (t.get("job_names") or {}).get("other") and now - float(t.get("jobs_at") or 0) >= LAST_SLOT_S
                    look = (held > 1 or (held and other)) if t["state"] == "running" else (held and other and late)
                    if t["id"] in due and t.get("job_names") and (look or (waits and other)) and (jobs := run_jobs(t["run_id"])):
                        waits = late and waits_elsewhere(t, jobs)
                        t["finished"], t["jobs_at"] = {"run": t["run_id"], "slots": _slot_counts(t) if waits else
                                                       finished_slots(t, jobs), "waits": t["run_id"] if waits else None}, now
        read_verdicts(tickets)
        sync_packed(tickets)
        for b in expire(tickets):
            print(f"finished orphaned ticket {b}")
        if _ACTIONS_OFF_SEEN:
            # A run listing of this tick said Actions is off, though the probe passed (a flapping answer):
            # global, so stop before pushing anything.
            with locked_state() as state:
                mark_unavailable(state, _ACTIONS_OFF_SEEN[-1])
            _save(tickets)
            return
        for t in tickets:
            if t["state"] == "waiting" and t.get("user") in (None, getpass.getuser()):
                t["owner_tick_at"] = time.time()
        dispatch(tickets, max_shared, persist = _save)
        sync_packed(tickets)
        if _ACTIONS_OFF_SEEN:
            # A push of this pass answered with it: the ones pushed after it started nothing either.
            with locked_state() as state:
                mark_unavailable(state, _ACTIONS_OFF_SEEN[-1])
                since = state["unavailable"]["since"]
            requeue_unstarted(tickets, since)
        _save(tickets)


def _save(tickets: list[dict]) -> None:
    with locked_state() as state:
        record_holds(state, tickets)
        mine_ids = {t["id"] for t in tickets}
        state["tickets"] = tickets + [t for t in state["tickets"] if t["id"] not in mine_ids]
        # A `cancel` that landed while this tick held its copy wins over the copy.
        gone = state.get("cancelled") or {}
        for t in state["tickets"]:
            if t["id"] in gone and t["state"] != "done":
                t["state"], t["conclusion"] = "done", "cancelled_by_user"
        state["cancelled"] = {k: v for k, v in gone.items() if v > time.time() - 7 * 86400}
        cutoff = time.time() - 7 * 86400
        state["tickets"] = [t for t in state["tickets"] if t["state"] != "done" or t["created"] > cutoff]


def _append_ticket(ticket: dict) -> None:
    with locked_state() as state:
        state["tickets"].append(ticket)


def cmd_submit(a) -> int:
    if getattr(a, "no_wait", False) and getattr(a, "wait", False):
        print("submit: --wait and --no-wait contradict each other; pick one", file = sys.stderr)
        return 2
    d = Path(a.dir).resolve()
    mode, osn = workflow_traits(d)
    why = check_dir(d)
    if why:
        print(f"REFUSED {a.branch}: {d}: {why}", file = sys.stderr)
        return 2
    try:
        with locked_state() as state:
            off = unavailable(state)
        if off:
            ok, why = probe_actions()       # a probe that lists runs again clears it at once
            with locked_state() as state:
                if ok:
                    clear_unavailable(state)
                    off = None
                elif ok is False:
                    mark_unavailable(state, why)
                    off = unavailable(state)
    except QueueUnavailable:
        off = None   # the append below reports the unreadable queue dir
    if off:
        print(f"NOT QUEUED {a.branch}: {unavailable_line(off)}", file = sys.stderr)
        return EX_TEMPFAIL
    tid = uuid.uuid4().hex[:10]
    spec, pack_key = None, None
    mf = d / "amd_ci_batch.json"
    if mf.is_file():
        try:
            spec = json.loads(mf.read_text(encoding = "utf-8"))
        except ValueError:
            spec = None
    group = workflow_group(d) if mode == "exclusive" else None
    est_min, long_t, warn = None, False, None
    if mode == "exclusive":
        # --est-min wins. A hand-written workflow (no scaffold.py manifest) is judged on its GPU jobs'
        # timeout-minutes; a scaffold.py branch is not (its batch budgets are ceilings, not run times).
        if getattr(a, "est_min", None):
            est_min, src = float(a.est_min), "--est-min"
        elif not (d / "amd_ci_batch.json").is_file():
            est_min, src = float(gpu_lane_minutes(d)), "its GPU jobs' timeout-minutes"
        else:
            est_min, src = None, ""
        key = hold_key({"dir": str(d), "user": getpass.getuser(), "branch": a.branch, "os": osn,
                        "wf_key": workflow_key(d), "spec": spec})
        try:
            with locked_state() as state:
                meas = measured_est(state, key)
                if meas and src != "--est-min":
                    # HOLD_MIN_SAMPLES+ measured holds of this kind beat a timeout bound or no estimate at all
                    est_min, src = meas[0], f"measured median of the last {meas[1]} runs of {key}"
                warn = est_warning(state, key, est_min, src) if not src.startswith("measured") else None
        except QueueUnavailable:
            warn = None
        long_t = est_min is not None and est_min > EXCL_LONG_MIN
        if warn:
            print(f"{a.branch}: {warn}", file = sys.stderr)
        if long_t and src.startswith("measured"):
            # Measured, not claimed: queued as long (behind the short tickets, never in the pending slot), not refused.
            print(f"{a.branch}: past runs of this kind held the GPU lane a median {est_min:.0f} min, over "
                  f"{EXCL_LONG_MIN:g}: queued as long", file = sys.stderr)
        elif long_t and not getattr(a, "long", False):
            print(f"REFUSED {a.branch}: this exclusive branch may hold the single GPU lane {est_min:.0f} min "
                  f"({src}), over "
                  f"AMD_CI_QUEUE_EXCLUSIVE_LONG_MIN={EXCL_LONG_MIN:g}, and every other session waits behind it. "
                  f"Split it into parts under that (as diffusion_bench does with -p1/-p2), pass --est-min M if it "
                  f"really runs shorter, or pass --long to queue it behind the short tickets "
                  f"(it goes first anyway after waiting {LONG_DEFER_S / 60:g} min).", file = sys.stderr)
            return 2
    scope = "workflow" if any(sc == "workflow" for _, sc in group_scopes(d)) else ("job" if group else None)
    # The manifest's own `packable` (scaffold.py before 12-12 said False for any repo-local probe) is not trusted:
    # pack_blockers() decides, and make_pack() still proves each member regenerates byte for byte at push time.
    blockers = pack_blockers(d, spec, mode, bool(a.pack), long_t)
    if not blockers:
        pack_key = json.dumps([a.remote, group, spec.get("os"), spec.get("globals_argv") or []]
                              + ([spec["profile"]] if spec.get("profile") else []))
    by_os = slots_by_os(d, osn)
    slots = by_os.get(osn, 1)
    gpu_jobs = group_jobs(d)
    try:
        _append_ticket({"id": tid, "dir": str(d), "branch": a.branch, "remote": a.remote,
                                 "mode": mode, "os": osn, "group": group, "group_scope": scope, "slots": slots,
                                 "slots_by_os": by_os, "control_jobs": len(control_jobs(d)),
                                 "job_names": slot_job_names(d), "state": "waiting", "created": time.time(),
                                 "gpu_jobs": gpu_jobs, "spec": spec, "pack_key": pack_key,
                                 "workflow_digest": dir_workflow_digest(d),
                                 **({"est_min": est_min, "long": long_t,
                                     "est_src": ("flag" if src == "--est-min" else
                                                 "measured" if src.startswith("measured") else "timeout")}
                                    if est_min is not None else {}),
                                 "long_ok": bool(getattr(a, "long", False)), "wf_key": workflow_key(d),
                                 "hold_family": hold_family(a.branch), **({"est_warning": warn} if warn else {}),
                                 "user": getpass.getuser(), "attempts": 0})
    except QueueUnavailable as e:
        print(f"NOT QUEUED {a.branch}: {e}. Nothing was pushed; fix the queue dir (or set AMD_CI_QUEUE_DIR) "
              f"and submit again, do not push the branch around the queue", file = sys.stderr)
        return 3
    print(f"queued {a.branch} as {tid} ({mode}, {osn}, {slots} job(s)"
          + (f", group {group}" if group else "") + (f", ~{est_min:.0f} min" if est_min else "")
          + (", long: after the short tickets, pushed only while the GPU lane is free" if long_t else "")
          + (", packable" if pack_key else "") + ")")
    if mode == "exclusive" and not pack_key:
        print(f"{a.branch}: not packable: {'; '.join(blockers)}")
    try:
        with locked_state() as state:
            print(os_legs_line(a.branch, osn, state["tickets"]))
    except QueueUnavailable:
        print(os_legs_line(a.branch, osn, []))
    if mode == "exclusive":
        try:
            with locked_state() as state:
                line = lane_line(state["tickets"], tid)
            if line:
                print(line)
        except QueueUnavailable:
            pass
    if a.no_wait:
        # Return now: an exclusive ticket can wait hours behind another branch's run, far past a 300 s tool
        # limit. A detached driver ticks until it is pushed; any other session's tick pushes it as well.
        with locked_state() as state:
            pos = queue_position(state["tickets"], tid)
        log = spawn_driver(tid, a.max_shared)
        if log:
            print(f"{a.branch}: waiting, position {pos} in the queue; a background driver pushes it (log {log}). "
                  f"Follow with `push_queue.py status`, or block on it in the background: "
                  f"`python {Path(__file__).resolve()} wait {tid}`")
            return 0
        print(f"{a.branch}: waiting, position {pos} in the queue, and NOT pushed until a tick runs as "
              f"{getpass.getuser()}: no background driver could start, and other users' ticks cannot read this dir. "
              f"Start the wait in the background now (Bash run_in_background): "
              f"`python {Path(__file__).resolve()} wait {tid} --until pushed`", file = sys.stderr)
        return 0
    return wait_ticket(tid, a.branch, "done", a.max_shared)


def os_legs_line(branch: str, osn: str, tickets: list[dict]) -> str:
    """Which OS legs this submit covers and which it does not, with the other leg's ticket when one is queued
    (scaffold.py names the Windows leg <branch>-win). Pure."""
    if osn == "windows":
        other_branch, mine, other = branch.removesuffix("-win"), "Windows 11 (+ a linux-control selector job)", "Linux ROCm"
    else:
        other_branch, mine, other = branch + "-win", "Linux ROCm", "Windows 11"
    twin = [t for t in tickets if t.get("branch") == other_branch and t.get("os") == ("linux" if osn == "windows" else "windows")]
    t = max(twin, key = lambda t: t.get("created", 0)) if twin else None
    state = (f"ticket {t['id']} ({t['branch']}, {t['state']}" + (f", {t['conclusion']}" if t.get("conclusion") else "") + ")"
             if t else "NOT queued" + (" (scaffold.py --windows ... for a Windows check: same gfx1151 hardware)"
                                       if osn != "windows" else ""))
    return f"OS legs: this branch runs {mine} on gfx1151; {other}: {state}"


def queue_position(tickets: list[dict], tid: str) -> int:
    """1-based place of a waiting ticket among the waiting ones, in plan() order (0 when it is not waiting).
    An exclusive ticket's place is in its GPU group's lane (exclusive_order), a shared one's in shared_order()."""
    me = next((t for t in tickets if t["id"] == tid), None)
    if me and me["state"] == "waiting" and me["mode"] == "exclusive":
        return next((i for i, t in enumerate(exclusive_order(tickets, _group(me)), 1) if t["id"] == tid), 0)
    return next((i for i, t in enumerate(shared_order(tickets), 1) if t["id"] == tid), 0)


def lane_line(tickets: list[dict], tid: str, now: float | None = None) -> str | None:
    """For a waiting exclusive ticket: who holds its GPU lane, since when, and who is ahead. Pure.
    Said at submit so a session sees a multi-hour wait up front instead of discovering it later."""
    me = next((t for t in tickets if t["id"] == tid), None)
    if not me or me["mode"] != "exclusive" or me["state"] != "waiting":
        return None
    now = time.time() if now is None else now
    g = _group(me)
    holders = [t for t in tickets if t["mode"] == "exclusive" and _group(t) == g and t["state"] in ("pushed", "running")]
    order = exclusive_order(tickets, g)
    ahead = order[:next((i for i, t in enumerate(order) if t["id"] == tid), len(order))]
    held = "; ".join(f"{t['branch']} ({owner(t) or '?'}, {t['state']} {int((now - t.get('pushed_at', now)) // 60)} min)"
                     for t in holders) or "free"
    owners: dict[str, int] = {}
    for t in ahead:
        owners[owner(t) or "?"] = owners.get(owner(t) or "?", 0) + 1
    return (f"exclusive lane {g}: held by {held}; {len(ahead)} ahead"
            + (f" ({', '.join(f'{o} x{n}' for o, n in owners.items())})" if owners else "")
            + ("; long: pushed only once the GPU is free, never parked in the pending slot" if pending_long(me) else "")
            + ". Accuracy-only work does not need this lane: scaffold.py --shared-gpu runs on the shared runners.")


def driver_dirs() -> list[Path]:
    """Where a detached driver may keep its log: the queue dir's shared drivers/ (made 1777 by whoever creates
    it), else a per-user dir. 12-13: drivers/ was daniel3's 0755 dir, so 24 ubuntu / daniel2 `--no-wait` submits
    hit EACCES, started no driver, and sat unpushed until a session ran `tick` by hand."""
    out = []
    try:
        out.append(queue_dir() / "drivers")
    except QueueUnavailable:
        pass
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    out.append(Path(base) / "amd_ci_queue_drivers")
    return out


def _ensure_driver_dir(logs: Path, shared: bool) -> None:
    logs.mkdir(parents = True, exist_ok = True)
    if shared:
        try:
            if logs.stat().st_uid == os.getuid() and (logs.stat().st_mode & 0o7777) != 0o1777:
                os.chmod(logs, 0o1777)   # every user's driver writes here; the sticky bit keeps logs their owner's
        except OSError:
            pass


def spawn_driver(tid: str, max_shared = None) -> str | None:
    """Start a detached `wait <tid> --until pushed` (own session). Its log goes under the queue dir's drivers/, or
    a per-user dir when that one is not writable for this user. Records the driver (pid, user, log) on the ticket,
    so `status` and other users' ticks can tell a ticket that will still be pushed from one nobody drives.
    The log path, or None when no driver could start."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "wait", tid, "--until", "pushed", "--through-outage"]
    if max_shared is not None:
        cmd += ["--max-shared", str(max_shared)]
    errs = []
    for i, logs in enumerate(driver_dirs()):
        try:
            _ensure_driver_dir(logs, shared = i == 0)
            log = logs / f"{tid}.log"
            with open(log, "ab") as fh:
                proc = subprocess.Popen(cmd, stdin = subprocess.DEVNULL, stdout = fh, stderr = subprocess.STDOUT,
                                        start_new_session = True, close_fds = True)
        except OSError as e:
            errs.append(f"{logs}: {e.strerror or e}")
            continue
        try:
            with locked_state() as state:
                t = next((x for x in state["tickets"] if x["id"] == tid), None)
                if t is not None:
                    t["driver"] = {"pid": proc.pid, "user": getpass.getuser(), "log": str(log), "started": time.time()}
        except QueueUnavailable:
            pass
        return str(log)
    print(f"push_queue: could not start the background driver ({'; '.join(errs)})", file = sys.stderr)
    return None


def pid_alive(pid) -> bool | None:
    """True / False for a pid on this host (another user's process answers EPERM: alive), None when unknown."""
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (TypeError, ValueError, OSError):
        return None
    return True


def driver_alive(t: dict) -> bool | None:
    """Whether the ticket's recorded `--no-wait` driver still runs (None: no driver recorded)."""
    drv = t.get("driver") or {}
    return pid_alive(drv["pid"]) if drv.get("pid") else None


def wait_ticket(tid: str, branch: str, until: str, max_shared = None, through_outage: bool = False) -> int:
    """Tick until the ticket is done (`until` done: exit 0 on a successful run) or confirmed pushed (`until`
    pushed: exit 0 once pushed; EX_TEMPFAIL when Actions is off, the ticket staying queued, unless
    `through_outage`, the detached driver's mode, which keeps ticking until Actions is back)."""
    told = False
    while True:
        tick(max_shared)
        with locked_state() as state:
            t = next((x for x in state["tickets"] if x["id"] == tid), None)
            pack = next((x for x in state["tickets"] if t and x["id"] == t.get("pack_id")), None)
            off = unavailable(state)
        if t is None:
            print(f"{branch}: ticket {tid} is no longer in the queue", file = sys.stderr)
            return 1
        if off and not told and t["state"] != "done":
            print(f"{branch}: still queued ({tid}); {unavailable_line(off)}", file = sys.stderr)
            if until == "pushed" and not through_outage:
                return EX_TEMPFAIL   # stays queued: the first tick after Actions is back pushes it
        told = bool(off)
        if t["state"] == "done":
            if pack:
                label = next((f"q{k}" for k, m in enumerate(pack.get("members") or [], 1) if m == tid), "?")
                print(f"{branch}: ran as target {label} of {pack['branch']}")
            print(f"{branch}: {t.get('conclusion')} run={t.get('run_id')}"
                  + (f" ({t['last_error']})" if t.get("conclusion") in ("push_failed", "push_refused") else "")
                  + (f" verdict: {v}" if (v := verdict_text(t)) else ""))
            return 0 if t.get("conclusion") == "success" else 1
        if until == "pushed" and no_wait_done(t, pack):
            print(f"{branch}: pushed ({t['state']}) run={t.get('run_id') or (pack or {}).get('run_id')}")
            return 0
        time.sleep(POLL_S)


def cmd_wait(a) -> int:
    with locked_state() as state:
        got = find_ticket(state.get("tickets") or [], a.ticket)
        done = [t for t in state.get("tickets") or [] if t["state"] == "done" and a.ticket in (t["id"], t.get("branch"))]
    if len(got) > 1:
        print(f"{a.ticket!r} matches {len(got)} live tickets ({', '.join(t['id'] for t in got)}); name one by id",
              file = sys.stderr)
        return 2
    t = (got or done[-1:] or [None])[0]
    if t is None:
        print(f"no ticket {a.ticket!r} (see `push_queue.py status`)", file = sys.stderr)
        return 1
    return wait_ticket(t["id"], t["branch"], a.until, a.max_shared, a.through_outage)


def no_wait_done(t: dict, pack: dict | None) -> bool:
    """`--no-wait` returns once the push is confirmed: the ticket (or the pack it rides in) is pushed or running
    and not a provisional reservation made before its push."""
    if t["state"] in ("pushed", "running"):
        return not t.get("provisional")
    return t["state"] == "packed" and bool(pack) and pack["state"] in ("pushed", "running") \
        and not pack.get("provisional")


def cmd_status(_a) -> int:
    with locked_state() as state:
        tickets = list(state["tickets"])
        off = unavailable(state)
        state = {"cancel_pending": dict(state.get("cancel_pending") or {})}
    live = sorted((t for t in tickets if t["state"] != "done"),
                  key = lambda t: (t.get("priority", 0), t["created"]))
    print(f"queue dir {queue_dir()}  live {len(live)}  done (7 d) {len(tickets) - len(live)}")
    if off:
        print(unavailable_line(off))
    for line in runner_status_lines():
        print(line)
    for key, e in sorted((state.get("cancel_pending") or {}).items()):
        print(f"  cancel-pending {e.get('branch')} run={e.get('run_id')} attempts={e.get('attempts', 0)}: "
              f"{str(e.get('last_error') or '')[-160:]}")
    for i, t in enumerate(live):
        extra = (f" members={len(t['members'])}" if t.get("members") else "") \
            + (f" pack={t['pack_id']}" if t.get("pack_id") else "") + (f" group={t['group']}" if t.get("group") else "")
        print(f"  {i + 1:>2} {t['state']:<8} {t['mode']:<9} {t['os']:<7} {t['branch']}  "
              f"user={t['user']} jobs={t.get('slots', 1)} attempts={t.get('attempts', 0)} run={t.get('run_id')}{extra}")
        if t["state"] == "waiting" and t.get("user") not in (None, getpass.getuser()) \
                and not os.access(Path(str(t.get("dir") or "/")).parent, os.X_OK):
            alive = driver_alive(t)
            print(f"       unreachable from {getpass.getuser()}: only {t['user']}'s tick pushes it; "
                  + ({True: "their driver is running", False: f"their driver exited: {t['user']} must run "
                      f"`push_queue.py wait {t['id']} --until pushed` (or tick)", None: "no driver recorded"}[alive]))
        elif t["state"] == "waiting" and driver_alive(t) is False:
            print(f"       its --no-wait driver exited: run `push_queue.py wait {t['id']} --until pushed` in the background")
        if t.get("last_error") and t["state"] == "waiting":
            # only while it still matters: a later successful push clears it (push())
            print(f"       last push error ({t.get('push_failures', 0)}/{MAX_PUSH_FAILURES}): {t['last_error'][-160:]}")
    for line in failed_lines(tickets, getpass.getuser()) + ended_lines(tickets, getpass.getuser()):
        print(line)
    return 0


FAILED_SHOW_S = 3600
ENDED_SHOW = 20


def ended_lines(tickets: list, user: str, now: float | None = None) -> list[str]:
    """This user's runs that ended in the last FAILED_SHOW_S, the newest ENDED_SHOW: GitHub's result, then the verdict."""
    now = time.time() if now is None else now
    got = sorted((t for t in tickets if t["state"] == "done" and t.get("run_id") and t.get("user") in (None, user)
                  and not t.get("members") and now - float(t.get("ended_at") or 0) <= FAILED_SHOW_S),
                 key = lambda t: t["ended_at"])
    return ([f"  ended in the last {FAILED_SHOW_S // 60} min: {len(got)}" + (f", the last {ENDED_SHOW}" if len(got) > ENDED_SHOW else "")] if got else []) \
        + [f"    {t.get('conclusion')} run={t['run_id']} {t['os']} {t['branch']}  {verdict_text(t)[:240]}" for t in got[-ENDED_SHOW:]]


def failed_lines(tickets: list, user: str, now: float | None = None) -> list[str]:
    """This user's tickets that ended push_failed / push_refused in the last FAILED_SHOW_S, with git's error: they
    never pushed, so no run exists for them and a `gh run list --branch` poll would wait forever (12-15)."""
    now = time.time() if now is None else now
    bad = [t for t in tickets if t["state"] == "done" and t.get("conclusion") in ("push_failed", "push_refused")
           and t.get("user") in (None, user) and now - float(t.get("ended_at") or 0) <= FAILED_SHOW_S]
    out = []
    for t in sorted(bad, key = lambda t: t.get("ended_at") or 0):
        out.append(f"  FAILED {t['conclusion']} {t['os']} {t['branch']} ({t['id']}), never pushed, no run: "
                   f"{str(t.get('last_error') or '')[-200:]}")
    return out


# ---------------------------------------------------------------------------------------------- runner health
# A runner (host) failing far more often than its peers is worth draining. Runners are ephemeral
# ("ephemeral-devlab-x2-la03-s05-d02-148618592470": host la03-s05, device d02, one name per job), so the tally
# keys on the host and the host-device. runs-on only SELECTS by labels and every gfx1151 host carries the same
# ones ([self-hosted, <OS>, strix-halo, devlab-dispatch]); GitHub has no label negation and no runner-name
# selector, so a workflow cannot steer around one host: draining it is a runner-admin action (admin_action()).
RUNNER_WINDOW_H = float(os.environ.get("AMD_CI_RUNNER_WINDOW_H", "24"))
RUNNER_MIN_JOBS = int(os.environ.get("AMD_CI_RUNNER_MIN_JOBS", "5"))
RUNNER_RATIO = float(os.environ.get("AMD_CI_RUNNER_RATIO", "2.0"))
RUNNER_MIN_RATE = float(os.environ.get("AMD_CI_RUNNER_MIN_RATE", "0.3"))
RUNNER_MAX_RUNS = int(os.environ.get("AMD_CI_RUNNER_MAX_RUNS", "80"))
RUNNERS_FILE = "runners.json"


def runner_key(name: str, level: str = "host") -> str:
    """'ephemeral-devlab-x2-la03-s05-d02-148618592470' -> 'la03-s05' (host) / 'la03-s05-d02' (device). Names
    outside that scheme keep their name minus a trailing numeric job id."""
    n = re.sub(r"^ephemeral-", "", (name or "").strip())
    n = re.sub(r"^devlab-x\d+-", "", n)
    n = re.sub(r"-\d{6,}$", "", n)
    if level == "host":
        n = re.sub(r"-d\d+$", "", n)
    return n or "?"


def job_os(job: dict) -> str:
    labels = [str(x).lower() for x in job.get("labels") or []]
    return "windows" if "windows" in labels else "linux" if "linux" in labels else "other"


def runner_tally(jobs: list[dict], level: str = "host") -> dict:
    """{(os, runner): {"total", "failed", "rate", "runs": [failed run ids]}} over jobs that ran to a verdict
    (success / failure). Cancelled and skipped jobs say nothing about the runner; a job with no runner_name never
    reached one."""
    out: dict = {}
    for j in jobs:
        concl, name = j.get("conclusion"), j.get("runner_name")
        if concl not in ("success", "failure") or not name:
            continue
        e = out.setdefault((job_os(j), runner_key(name, level)), {"total": 0, "failed": 0, "runs": []})
        e["total"] += 1
        if concl == "failure":
            e["failed"] += 1
            if j.get("run_id") is not None:
                e["runs"].append(j["run_id"])
    for e in out.values():
        e["rate"] = e["failed"] / e["total"]
    return out


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    n = len(xs)
    return 0.0 if not n else xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def flag_runners(tally: dict, min_jobs: int = RUNNER_MIN_JOBS, ratio: float = RUNNER_RATIO,
                 min_rate: float = RUNNER_MIN_RATE) -> list[dict]:
    """Runners whose failure rate is >= `ratio` x the median of their PEERS (same OS, each with >= min_jobs) and
    >= min_rate, on >= min_jobs jobs. Peers exclude the runner itself, so one bad host cannot lift the bar it is
    judged by; with no peer the runner is never flagged (a pool-wide failure is not a runner fault)."""
    flagged = []
    for (os_, name), e in sorted(tally.items()):
        if e["total"] < min_jobs or e["rate"] < min_rate:
            continue
        peers = [p["rate"] for (o, n), p in tally.items() if o == os_ and n != name and p["total"] >= min_jobs]
        if not peers:
            continue
        med = _median(peers)
        if e["rate"] >= ratio * med:
            flagged.append({"os": os_, "runner": name, "failed": e["failed"], "total": e["total"],
                            "rate": round(e["rate"], 3), "peer_median": round(med, 3), "runs": e["runs"][-5:]})
    return flagged


def admin_action(f: dict) -> str:
    return (f"{f['runner']} ({f['os']}) fails {f['failed']}/{f['total']} jobs ({f['rate']:.0%}) vs peer median "
            f"{f['peer_median']:.0%}. A workflow cannot avoid it: runs-on selects by labels only, with no negation "
            f"and no runner name, and every gfx1151 host carries [self-hosted, {f['os'].capitalize()}, strix-halo, "
            f"devlab-dispatch]. Runner admin: drain host {f['runner']} (stop the devlab-dispatch spawner there, or "
            f"register its runners without the 'strix-halo' label) until it is repaired; then rerun "
            f"`push_queue.py runners`. Failing runs: {', '.join(map(str, f['runs']))}")


def format_tally(tally: dict) -> list[str]:
    rows = []
    for (os_, name), e in sorted(tally.items(), key = lambda kv: (kv[0][0], -kv[1]["rate"], kv[0][1])):
        rows.append(f"  {os_:<7} {name:<20} failed {e['failed']:>3}/{e['total']:<3} ({e['rate']:.0%})")
    return rows


def fetch_runner_jobs(hours: float = RUNNER_WINDOW_H, max_runs: int = RUNNER_MAX_RUNS,
                      name_re: str = "") -> list[dict]:
    """Jobs (with run_id, runner_name, labels, conclusion) of the fork's completed amd-ci-* runs created in the last
    `hours`, newest first, at most `max_runs` runs (one jobs call per run). name_re filters on the run name."""
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - hours * 3600))
    runs = _gh_json(["run", "list", "-R", HOST_REPO, "-L", "1000", "--status", "completed",
                     "--json", "databaseId,name,headBranch,createdAt,conclusion"]) or []
    pat = re.compile(name_re) if name_re else None
    runs = [r for r in runs if (r.get("createdAt") or "") >= since and str(r.get("headBranch", "")).startswith("amd-ci")
            and r.get("conclusion") in ("success", "failure") and (pat is None or pat.search(r.get("name") or ""))]
    jobs: list[dict] = []
    for r in runs[:max_runs]:
        got = _gh_json(["api", f"repos/{HOST_REPO}/actions/runs/{r['databaseId']}/jobs?per_page=100"])
        for j in (got or {}).get("jobs") or []:
            jobs.append({k: j.get(k) for k in ("run_id", "name", "runner_name", "labels", "conclusion")})
    return jobs


def runner_report(jobs: list[dict], level: str = "host") -> dict:
    tally = runner_tally(jobs, level)
    return {"checked": time.time(), "level": level, "jobs": len(jobs),
            "tally": [{"os": o, "runner": n, **{k: v for k, v in e.items() if k != "runs"}}
                      for (o, n), e in sorted(tally.items())],
            "flagged": flag_runners(tally)}


def cmd_runners(a) -> int:
    """Per-runner failure tally over recent amd-ci runs; flags outliers and prints the admin action. Writes
    runners.json in the queue dir, which `status` reads (status itself makes no GitHub call for it)."""
    if a.jobs_json:
        jobs = json.loads(Path(a.jobs_json).read_text(encoding = "utf-8"))
        jobs = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
    else:
        jobs = fetch_runner_jobs(a.hours, a.max_runs, a.name)
    rep = runner_report(jobs, a.level)
    print(f"runner tally ({a.level}) over {len(jobs)} jobs"
          + ("" if a.jobs_json else f" of the last {a.hours:g} h (<= {a.max_runs} runs)"))
    for row in format_tally(runner_tally(jobs, a.level)):
        print(row)
    for f in rep["flagged"]:
        print("FLAGGED " + admin_action(f))
    if not rep["flagged"]:
        print(f"no runner flagged (rule: >= {RUNNER_RATIO:g}x the peer median, >= {RUNNER_MIN_RATE:.0%}, "
              f">= {RUNNER_MIN_JOBS} jobs)")
    if not a.jobs_json:
        try:
            (queue_dir() / RUNNERS_FILE).write_text(json.dumps(rep, indent = 1), encoding = "utf-8")
        except (OSError, QueueUnavailable) as e:
            print(f"(not cached: {e})", file = sys.stderr)
    return 1 if rep["flagged"] else 0


def runner_status_lines(max_age_h: float = 48.0) -> list[str]:
    """The flagged runners of the last `runners` pass, for `status` (no network)."""
    try:
        rep = json.loads((queue_dir() / RUNNERS_FILE).read_text(encoding = "utf-8"))
    except (OSError, ValueError, QueueUnavailable):
        return []
    age_h = (time.time() - float(rep.get("checked") or 0)) / 3600
    if age_h > max_age_h:
        return []
    return [f"  RUNNER FLAGGED ({age_h:.1f} h old tally): {admin_action(f)}" for f in rep.get("flagged") or []]


def find_ticket(tickets: list[dict], key: str) -> list[dict]:
    """Live tickets whose id or branch is `key` (an id prefix of 4+ characters also matches)."""
    live = [t for t in tickets if t["state"] != "done"]
    exact = [t for t in live if key in (t["id"], t.get("branch"))]
    return exact or ([t for t in live if len(key) >= 4 and t["id"].startswith(key)])


def cancel_ticket(state: dict, key: str, user: str, force: bool = False, now: float | None = None) -> tuple[int, str, list]:
    """Withdraw one live ticket in `state` (under its lock): (exit code, message, runs to cancel on GitHub, each
    {id, branch, since, run_id}; run_id None while its run has not been seen).
    A pack takes its members with it; a packed member leaves the pack running for the others."""
    now = time.time() if now is None else now
    got = find_ticket(state.get("tickets") or [], key)
    if not got:
        return 1, f"no live ticket {key!r} (see `push_queue.py status`)", []
    if len(got) > 1:
        return 2, f"{key!r} matches {len(got)} live tickets ({', '.join(t['id'] for t in got)}); name one by id", []
    t = got[0]
    if t.get("user") not in (None, user) and not force:
        return 2, (f"ticket {t['id']} ({t['branch']}) belongs to {t.get('user')}; pass --force to cancel another "
                   f"user's ticket"), []
    by_id = {x["id"]: x for x in state["tickets"]}
    victims = [t] + [by_id[m] for m in t.get("members") or [] if m in by_id and by_id[m]["state"] != "done"]
    runs = []
    if t["state"] in ("pushed", "running"):
        # what retry_cancels() needs to find the run later: a pushed ticket's run may not exist yet
        runs.append({"id": t["id"], "branch": t["branch"], "since": t.get("pushed_at", now), "run_id": t.get("run_id")})
    tomb = state.setdefault("cancelled", {})
    for v in victims:
        v["state"], v["conclusion"] = "done", "cancelled_by_user"
        tomb[v["id"]] = now
    return 0, f"cancelled {t['branch']} ({t['id']}" + (f", {len(victims) - 1} pack member(s)" if len(victims) > 1 else "") + ")", runs


def try_cancel_run(entry: dict) -> tuple[str, str]:
    """One attempt at cancelling the run of a withdrawn ticket: (status, detail). status is `cancelled` (requested),
    `finished` (the run already completed: nothing to cancel), `no_run` (none on its branch yet), `denied` (a 403
    without a rate limit: this login cannot cancel there; final) or `failed` (rate limit, secondary limit, network)."""
    run_id = entry.get("run_id")
    if not run_id:
        run = latest_run(entry["branch"], entry.get("since") or 0)
        if run is None:
            return "no_run", "no run on its branch yet"
        run_id = entry["run_id"] = run.get("databaseId")
        if run.get("status") == "completed":
            return "finished", f"run {run_id} already finished ({run.get('conclusion')})"
    rc, out, err = _gh(["run", "cancel", str(run_id), "-R", HOST_REPO])
    if rc == 0:
        return "cancelled", f"run {run_id}: cancel requested"
    text = ((err or "") + " " + (out or "")).strip()
    if re.search(r"Cannot cancel a workflow run that is completed|run is already completed", text, re.I):
        return "finished", f"run {run_id} already finished"
    if re.search(r"must have admin rights", text, re.I) or (
            re.search(r"HTTP 403", text) and not re.search(r"rate limit", text, re.I)):
        return "denied", f"this login cannot cancel runs on {HOST_REPO}; ask the fork owner"
    return "failed", f"run {run_id}: cancel failed ({text[-200:]})"


def _pending_key(entry: dict) -> str:
    return entry.get("id") or entry["branch"]


def retry_cancels(now: float | None = None, attempt = None) -> list[str]:
    """Retry every cancel-pending marker (gh calls outside the state lock); a marker ends when its run is
    cancelled or finished, or CANCEL_PENDING_H after the cancel when the run never appeared. Every tick at first, then after a tenth of
    the marker's age, at most 10 min (12-31: two markers of one branch asked GitHub 669 and 587 times). Returns lines."""
    attempt = attempt or try_cancel_run
    now = time.time() if now is None else now
    with locked_state() as state:
        pending = json.loads(json.dumps(state.get("cancel_pending") or {}))
    pending = {k: e for k, e in pending.items()
               if now - float(e.get("last") or 0) >= min(600, (now - float(e.get("requested") or now)) / 10)}
    if not pending:
        return []
    results, lines = {}, []
    for key, entry in pending.items():
        status, detail = attempt(entry)
        entry["attempts"] = int(entry.get("attempts") or 0) + 1
        entry["last"], entry["last_error"] = now, detail
        if status in ("cancelled", "finished", "denied"):
            results[key] = None
            lines.append(detail if status == "denied" else f"cancel-pending {entry['branch']}: {detail}")
        elif now - float(entry.get("requested") or now) > CANCEL_PENDING_H * 3600:
            results[key] = None
            lines.append(f"cancel-pending {entry['branch']}: given up after {CANCEL_PENDING_H:g} h ({detail})")
        else:
            results[key] = entry
    with locked_state() as state:
        cur = state.setdefault("cancel_pending", {})
        for key, entry in results.items():
            if entry is None:
                cur.pop(key, None)
            elif key in cur:
                cur[key] = entry
        if not cur:
            state.pop("cancel_pending", None)
    for ln in lines:
        print(ln)
    return lines


def cmd_cancel(a) -> int:
    with locked_state() as state:
        rc, msg, runs = cancel_ticket(state, a.ticket, getpass.getuser(), a.force)
    print(msg, file = sys.stderr if rc else sys.stdout)
    now = time.time()
    for entry in runs:
        status, detail = try_cancel_run(entry)
        print(f"  {detail}")
        if status in ("no_run", "failed"):
            # Never dropped silently: the next ticks retry it and cancel the run once it appears.
            entry.update(requested = now, attempts = 1, last = now, last_error = detail)
            with locked_state() as state:
                state.setdefault("cancel_pending", {})[_pending_key(entry)] = entry
            print(f"  CANCEL PENDING: kept as a cancel-pending marker; every `push_queue.py tick` (any submit or "
                  f"wait) retries it and cancels the run once it appears (given up after {CANCEL_PENDING_H:g} h). "
                  f"`push_queue.py status` lists it")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest = "cmd", required = True)
    s = sub.add_parser("submit")
    s.add_argument("--dir", required = True)
    s.add_argument("--branch", required = True)
    s.add_argument("--remote", default = REMOTE)
    s.add_argument("--no-wait", action = "store_true",
                   help = "return right after the ticket is queued; a detached driver ticks until it is pushed "
                          "(then `status`, or `wait <id>` in the background)")
    s.add_argument("--wait", action = "store_true",
                   help = "block until the run concludes (the default; can take hours, so run it in the background)")
    s.add_argument("--max-shared", type = int, default = None,
                   help = f"runner jobs in flight per OS (default {MAX_SHARED})")
    s.add_argument("--est-min", type = float, default = None,
                   help = "exclusive: minutes the run holds the GPU lane (default: its GPU jobs' timeout-minutes)")
    s.add_argument("--long", action = "store_true",
                   help = f"exclusive: accept a run over {EXCL_LONG_MIN:g} min; it waits behind short tickets "
                          f"for up to {LONG_DEFER_S / 60:g} min")
    s.add_argument("--pack", dest = "pack", action = "store_true", default = True,
                   help = "the default (kept for old command lines): this single-target exclusive ticket may be "
                          "folded with other waiting tickets of the same owner, OS and flags into one gpu_batch "
                          "branch (one group slot, one install). It then shares the FIRST target's installed "
                          "dependencies; packing happens only when every member's dir is still exactly what its "
                          "manifest scaffolds to")
    s.add_argument("--no-pack", dest = "pack", action = "store_false",
                   help = "never fold this ticket into a pack (it runs alone, on its own install)")
    w = sub.add_parser("wait", help = "block on a queued ticket (ticking meanwhile) until it is pushed or done")
    w.add_argument("ticket", help = "ticket id (or a 4+ character prefix) or branch")
    w.add_argument("--until", choices = ("pushed", "done"), default = "done")
    w.add_argument("--max-shared", type = int, default = None)
    w.add_argument("--through-outage", action = "store_true", help = argparse.SUPPRESS)
    t = sub.add_parser("tick")
    t.add_argument("--max-shared", type = int, default = None)
    sub.add_parser("status")
    r = sub.add_parser("runners", help = "per-runner failure tally of recent amd-ci runs; flags outliers (exit 1) "
                                         "and names the runner-admin action (a workflow cannot exclude a runner)")
    r.add_argument("--hours", type = float, default = RUNNER_WINDOW_H)
    r.add_argument("--max-runs", type = int, default = RUNNER_MAX_RUNS, help = "one jobs API call per run")
    r.add_argument("--name", default = "", help = "regex on the run name, e.g. 'Windows.*diffusion_bench'")
    r.add_argument("--level", choices = ("host", "device"), default = "host")
    r.add_argument("--jobs-json", default = None, help = "tally this saved job list (offline) instead of GitHub")
    c = sub.add_parser("cancel", help = "withdraw a queued / pushed / running ticket and cancel its run")
    c.add_argument("ticket", nargs = "?", help = "ticket id (or a 4+ character prefix) or branch, from `status`")
    c.add_argument("--branch", default = None, help = "the same as naming the branch as the ticket")
    c.add_argument("--force", action = "store_true", help = "cancel another user's ticket")
    a = ap.parse_args()
    try:
        if a.cmd == "submit":
            return cmd_submit(a)
        if a.cmd == "tick":
            tick(a.max_shared)
            return 0
        if a.cmd == "cancel":
            if bool(a.ticket) == bool(a.branch):
                ap.error("cancel takes one ticket: `cancel <id|branch>` or `cancel --branch <branch>`")
            a.ticket = a.ticket or a.branch
            return cmd_cancel(a)
        if a.cmd == "wait":
            return cmd_wait(a)
        if a.cmd == "runners":
            return cmd_runners(a)
        return cmd_status(a)
    except QueueUnavailable as e:
        print(f"push_queue: {e}. Queued tickets stay as they are; fix the queue dir (or set AMD_CI_QUEUE_DIR) "
              f"and rerun, do not push branches around the queue", file = sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
