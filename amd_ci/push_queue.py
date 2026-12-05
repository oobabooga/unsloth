#!/usr/bin/env python3
"""Host-wide FIFO for pushing AMD CI branches, so queued runs wait their turn instead of evicting each other.

GitHub keeps one running job plus ONE waiter per concurrency group and a third arrival cancels the
waiter. Every exclusive GPU job joins `amd-ci-gfx1151-gpu` (Linux) or `amd-ci-gfx1151-gpu-windows`,
so sessions pushing at once evict each other's queued measurements. This queue sits in front of the push:

  exclusive  per group, at most one of this host's exclusive tickets is pushed-but-not-running at a
             time; the next is pushed only once EVERY GPU-group job of the previous one has started
             (a chained t0_trial -> m1_cells run is not "running" while m1_cells still has to queue)
  packed     opt-in (`submit --pack`): waiting single-target exclusive tickets with the same flags,
             remote and group, each dir still byte-identical to what its manifest scaffolds to, are
             folded into ONE branch (one gpu_batch job, one group slot, one verdict per target; the
             first target's dependencies are installed for all) and pushed; only then do the members
             follow that pack ticket to its conclusion
  shared     (`scaffold.py --shared-gpu`, suites-only, Windows) runner jobs in flight capped per OS:
             Linux 24 of 28 runners, Windows 14 of 16 (AMD_CI_QUEUE_MAX_SHARED_LINUX / _WINDOWS); a
             ticket counts as many slots as it has jobs on its OS
  evicted    a GPU job cancelled before any of its steps ran goes back to the FRONT of the queue
  failed     a push that fails frees its slot at once; three failures (or a deleted dir) end it
  refused    a dir with nothing to test (no workflow, or a probe / criteria / patch the workflow names
             but the commit lacks) is refused at submit and at push, never pushed as an empty commit

  python amd_ci/push_queue.py submit --dir ci_pr123 --branch amd-ci-pr123   # enqueue, dispatch, wait
  python amd_ci/push_queue.py submit ... --no-wait                          # enqueue and return
  python amd_ci/push_queue.py tick                                          # one dispatch pass
  python amd_ci/push_queue.py status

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
_BOTH = os.environ.get("AMD_CI_QUEUE_MAX_SHARED")
MAX_SHARED = {"linux": int(os.environ.get("AMD_CI_QUEUE_MAX_SHARED_LINUX", _BOTH or "24")),
              "windows": int(os.environ.get("AMD_CI_QUEUE_MAX_SHARED_WINDOWS", _BOTH or "14"))}
PACK_MAX = int(os.environ.get("AMD_CI_QUEUE_PACK_MAX", "4"))
POLL_S = int(os.environ.get("AMD_CI_QUEUE_POLL_S", "120"))
MAX_ATTEMPTS = int(os.environ.get("AMD_CI_QUEUE_MAX_ATTEMPTS", "20"))
MAX_PUSH_FAILURES = 3
# A ticket nobody advanced for this long is an orphan (its session is gone): finished, never pushed late.
MAX_WAIT_H = float(os.environ.get("AMD_CI_QUEUE_MAX_WAIT_H", "72"))
# A `pushed` ticket whose run never showed up holds the exclusive slot for good: finished after this.
NO_RUN_H = float(os.environ.get("AMD_CI_QUEUE_NO_RUN_H", "6"))
GH_TIMEOUT_S = 60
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
    d.mkdir(parents = True, exist_ok = True)
    try:
        os.chmod(d, 0o777)
    except OSError:
        pass
    return d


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
    fd = _open_lock(d / "queue.lock")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = d / "queue.json"
        state = json.loads(path.read_text(encoding = "utf-8")) if path.exists() else {"tickets": []}
        yield state
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent = 1), encoding = "utf-8")
        os.replace(tmp, path)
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
    fd = _open_lock(queue_dir() / "tick.lock")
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


def workflow_traits(directory: Path) -> tuple[str, str]:
    """(mode, os) from the parsed workflow: exclusive iff any job joins a GPU group (Linux or Windows)."""
    jobs = _jobs(directory)
    mode = "exclusive" if workflow_group(directory) else "shared"
    # The Windows template also carries a tiny linux-control job; the branch counts as Windows.
    osn = "windows" if any("windows" in _labels(j) for _, j in jobs) else "linux"
    return mode, osn


def workflow_slots(directory: Path, osn: str) -> int:
    """Runner jobs the branch puts on its OS at once: matrix axes multiplied, plus every `include` entry
    (an upper bound: an entry may only decorate an existing leg)."""
    label = "windows" if osn == "windows" else "linux"
    n = 0
    for _, job in _jobs(directory):
        if label not in _labels(job):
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
    return max(1, n)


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
    return [str(j.get("name") or k) for k, j in jobs if _gpu_group(j)]


def _name_pattern(name: str) -> re.Pattern:
    """A declared job name as GitHub shows it: `${{ ... }}` expanded to anything, otherwise literal (no
    matrix suffix: GPU-group matrices are refused at submit)."""
    parts = re.split(r"\$\{\{.*?\}\}", name)
    return re.compile(r"\A" + ".*?".join(map(re.escape, parts)) + r"\Z", re.S)


def _ticket_gpu_jobs(ticket: dict, jobs: list[dict]) -> list[dict]:
    names = list(ticket.get("gpu_jobs") or [])
    if names:
        pats = [_name_pattern(n) for n in names]
        return [j for j in jobs if any(p.fullmatch(j.get("name") or "") for p in pats)]
    return [j for j in jobs if re.search(r"GPU|exclusive", j.get("name") or "")]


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
    free = list(gpu)
    for name in sorted(names, key = lambda n: "${{" in n):   # literal names claim their job first
        pat = _name_pattern(name)
        k = next((i for i, j in enumerate(free) if pat.fullmatch(j.get("name") or "")), None)
        if k is None:
            return False
        free.pop(k)
    return True


def _job_ran_steps(job: dict) -> bool:
    return any(s.get("conclusion") in ("success", "failure") for s in job.get("steps") or [])


def _group(t: dict) -> str:
    return t.get("group") or (WINDOWS_GPU_GROUP if t.get("os") == "windows" else GPU_GROUP)


def _cap(max_shared, osn: str) -> int:
    if isinstance(max_shared, dict):
        return int(max_shared.get(osn, MAX_SHARED.get(osn, 12)))
    return int(max_shared if max_shared is not None else MAX_SHARED.get(osn, 12))


def plan(tickets: list[dict], max_shared: int | dict | None = None) -> list[str]:
    """Ticket ids to push now, oldest first. Pure: selftest drives it directly.

    exclusive: per GPU group, nothing pushed while one of ours is still `pushed` (waiting in GitHub's
               group, or a chained GPU job of it still has to queue).
    shared: per OS, the runner jobs of pushed + running tickets stay at or under the OS cap (an int
            caps every OS alike); a ticket larger than the cap goes alone once nothing is in flight.
    """
    live = [t for t in tickets if t["state"] in ("waiting", "pushed", "running")]
    order = sorted(live, key = lambda t: (t.get("priority", 0), t["created"]))
    out: list[str] = []
    blocked = {_group(t) for t in live if t["mode"] == "exclusive" and t["state"] == "pushed"}
    inflight: dict[str, int] = {}
    for t in live:
        if t["mode"] == "shared" and t["state"] in ("pushed", "running"):
            inflight[t["os"]] = inflight.get(t["os"], 0) + int(t.get("slots", 1))
    for t in order:
        if t["state"] != "waiting":
            continue
        if t["mode"] == "exclusive":
            if _group(t) not in blocked:
                out.append(t["id"])
                blocked.add(_group(t))
            continue
        used, need = inflight.get(t["os"], 0), int(t.get("slots", 1))
        if used + need <= _cap(max_shared, t["os"]) or used == 0:
            out.append(t["id"])
            inflight[t["os"]] = used + need
    return out


def pack_mates(t: dict, tickets: list[dict], limit: int = PACK_MAX) -> list[dict]:
    """Waiting exclusive tickets to fold into `t`'s push: same pack key (OS, scaffold flags, remote,
    group: set only by `submit --pack`), same user (the pack dir is made beside their dirs), same
    remote and GPU group, single target each, oldest first. Pure."""
    if not t.get("pack_key") or limit < 2:
        return []
    mates = [w for w in tickets if w is not t and w["state"] == "waiting" and w["mode"] == "exclusive"
             and w.get("pack_key") == t["pack_key"] and w.get("user") == t.get("user") and not w.get("members")
             and w.get("remote", REMOTE) == t.get("remote", REMOTE) and _group(w) == _group(t)]
    mates.sort(key = lambda w: (w.get("priority", 0), w["created"]))
    return mates[:limit - 1]


def _requeue(ticket: dict) -> None:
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
    gpu = _ticket_gpu_jobs(ticket, jobs) if jobs and ticket.get("mode") == "exclusive" else []
    if gpu:
        if any(j.get("conclusion") == "cancelled" and not _job_ran_steps(j) for j in gpu):
            _requeue(ticket)   # evicted from the group; the suites job may still be running
        elif run.get("status") == "completed":
            ticket["state"], ticket["conclusion"] = "done", run.get("conclusion")
        elif _all_gpu_jobs_started(ticket, gpu):
            ticket["state"] = "running"
        return
    if run.get("status") in ("in_progress",):
        # An exclusive ticket keeps its reservation until a jobs listing shows every GPU job started:
        # a missing or partial listing (only the suites job yet) proves nothing about the GPU job. A
        # workflow-level group is left as a whole: the run in progress has it.
        if ticket.get("mode") != "exclusive" or ticket.get("group_scope") == "workflow":
            ticket["state"] = "running"
    elif run.get("status") == "completed":
        if run.get("conclusion") == "cancelled" and gpu_steps_ran is False and ticket["state"] == "pushed":
            _requeue(ticket)
        else:
            ticket["state"], ticket["conclusion"] = "done", run.get("conclusion")


def _gh_json(args: list[str]):
    try:
        p = subprocess.run(["gh", *args], capture_output = True, text = True, timeout = GH_TIMEOUT_S)
        return json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else None
    except (subprocess.TimeoutExpired, ValueError):
        return None


def latest_run(branch: str, since: float) -> dict | None:
    runs = _gh_json(["run", "list", "-R", HOST_REPO, "-b", branch, "-L", "10",
                     "--json", "databaseId,status,conclusion,createdAt"]) or []
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since - 30))
    runs = [r for r in runs if r.get("createdAt", "") >= stamp]
    return max(runs, key = lambda r: r["createdAt"]) if runs else None


def run_jobs(run_id) -> list[dict] | None:
    got = _gh_json(["run", "view", str(run_id), "-R", HOST_REPO, "--json", "jobs"])
    return got.get("jobs") if got else None


def gpu_steps_ran(run_id) -> bool | None:
    jobs = _gh_json(["run", "view", str(run_id), "-R", HOST_REPO, "--json", "jobs"])
    if not jobs:
        return None
    # The suites job stays green when only the GPU job is evicted, so judge the GPU job alone.
    all_jobs = jobs.get("jobs", [])
    gpu = [j for j in all_jobs if "GPU" in (j.get("name") or "")] or all_jobs
    return any(s.get("conclusion") in ("success", "failure") for j in gpu for s in j.get("steps") or [])


def _push_failed(ticket: dict, why: str) -> bool:
    ticket["push_failures"] = ticket.get("push_failures", 0) + 1
    ticket["last_error"] = why[-300:]
    if ticket["push_failures"] >= MAX_PUSH_FAILURES or not Path(ticket["dir"]).is_dir():
        ticket["state"], ticket["conclusion"] = "done", "push_failed"
    print(f"push failed for {ticket['branch']}: {why[-300:]}")
    return False


def _push_refused(ticket: dict, why: str) -> bool:
    """Nothing to test: finished at once (a retry would push the same nothing), and said on stderr."""
    ticket["state"], ticket["conclusion"], ticket["last_error"] = "done", "push_refused", why[-600:]
    print(f"REFUSED {ticket['branch']}: {why}", file = sys.stderr)
    return False


# Toolkit paths a workflow names: `amd_ci/probes/x.py`, PowerShell's `amd_ci\lib\gate.py`, the --patch file.
_TOOLKIT_REF = re.compile(r"amd_ci/[A-Za-z0-9_.+/-]+\.(?:py|ps1|sh|diff|patch)\b")
_PATCH_REF = re.compile(r'^\s*PATCH_FILE:\s*"([^"]+)"', re.M)


def workflow_refs(texts: list[str]) -> set[str]:
    """Repo-relative files the workflows run from the branch itself (probe, criteria, lib, patch)."""
    out: set[str] = set()
    for text in texts:
        # YAML comment lines name no file a step runs (a note about a file the branch lacks is no reason to refuse)
        text = "\n".join(ln for ln in text.replace("\\", "/").splitlines() if not ln.lstrip().startswith("#"))
        out.update(_TOOLKIT_REF.findall(text))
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
    """nothing_to_test() for a dir on disk, before it is queued."""
    wfs = sorted((d / ".github" / "workflows").glob("*.y*ml"))
    files = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and ".git" not in p.relative_to(d).parts}
    return nothing_to_test(files, [p.read_text(encoding = "utf-8") for p in wfs])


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
        return subprocess.run(git + list(a), check = True, capture_output = True, text = True, timeout = 120).stdout

    try:
        if not (d / ".git").exists():
            subprocess.run(git + ["init", "-q"], check = True, timeout = 60)
            subprocess.run(git + ["checkout", "-q", "-b", ticket["branch"]], check = True, timeout = 60)
        # Always stage the dir as it is now. A dir with a .git (an earlier submit, or one interrupted
        # right after `git init`) used to get only `commit --allow-empty`: its edits never left the
        # machine and an interrupted init pushed an empty tree.
        subprocess.run(git + ["add", "-A"], check = True, timeout = 120)
        has_head = subprocess.run(git + ["rev-parse", "-q", "--verify", "HEAD^{commit}"],
                                  capture_output = True, timeout = 60).returncode == 0
        staged = subprocess.run(git + ["diff", "--cached", "--quiet"], timeout = 120).returncode != 0
        files = set(out("ls-files", "-z").split("\0")) - {""}
        texts = [out("show", f":{f}") for f in sorted(files)
                 if f.startswith(".github/workflows/") and f.endswith((".yml", ".yaml"))]
        why = nothing_to_test(files, texts)
        if why:
            return _push_refused(ticket, f"{d}: {why}")
        if staged or not has_head:
            subprocess.run(git + ["commit", "-q", "-m", f"AMD CI {ticket['branch']}"], check = True, timeout = 120)
        else:
            # Unchanged and already committed: still a new commit, since a HEAD that is already on the
            # remote would push nothing, start no run, and hold its slot until NO_RUN_H expires it.
            subprocess.run(git + ["commit", "-q", "--allow-empty", "-m", "Rerun from the AMD CI queue"],
                           check = True, timeout = 120)
        p = subprocess.run(git + ["push", "-q", ticket.get("remote", REMOTE), f"HEAD:refs/heads/{ticket['branch']}"],
                           capture_output = True, text = True, timeout = PUSH_TIMEOUT_S)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        return _push_failed(ticket, str(e) + (f": {e.stderr.strip()}" if getattr(e, "stderr", None) else ""))
    if p.returncode != 0:
        return _push_failed(ticket, p.stderr.strip())
    ticket["pushes"] = ticket.get("pushes", 0) + 1
    ticket["state"], ticket["pushed_at"] = "pushed", time.time()
    print(f"{time.strftime('%H:%M')} pushed {ticket['branch']} ({ticket['mode']}, {ticket['os']})")
    return True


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
            p = subprocess.run([sys.executable, str(SCAFFOLD), "--batch", str(batch), "--out", str(out),
                                "--branch", m["branch"], *m["spec"].get("globals_argv", [])],
                               capture_output = True, text = True, timeout = 300)
            return p.returncode == 0 and tree_digest(out) == tree_digest(Path(m["dir"]))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return False


def make_pack(members: list[dict]) -> dict | None:
    """Scaffold ONE branch holding every member's target (scaffold.py --batch: one gpu_batch job, one
    group slot) beside the first member's dir. Only members whose dir regenerates exactly (unchanged
    since scaffolding, same toolkit) qualify; otherwise None and the members are pushed one by one."""
    bad = [m["branch"] for m in members if not regenerates_exactly(m)]
    if bad:
        print(f"not packing: {', '.join(bad)} changed since scaffolding (or another toolkit); pushing one by one")
        return None
    pid = uuid.uuid4().hex[:8]
    branch = f"amd-ci-pack-{pid}"
    out = Path(members[0]["dir"]).parent / branch
    targets = []
    for k, m in enumerate(members, 1):
        t = _target_json(m)
        t["label"] = f"q{k}"
        targets.append(t)
    try:
        out.mkdir(parents = True, exist_ok = False)
        (out / "pack_targets.json").write_text(json.dumps({"targets": targets, "members": [
            {"label": f"q{k}", "ticket": m["id"], "branch": m["branch"]} for k, m in enumerate(members, 1)]},
            indent = 1), encoding = "utf-8")
        p = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "scaffold.py"), "--batch",
                            str(out / "pack_targets.json"), "--out", str(out), "--branch", branch,
                            *members[0]["spec"].get("globals_argv", [])],
                           capture_output = True, text = True, timeout = 300)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"packing failed ({e}); pushing one by one")
        return None
    if p.returncode != 0 or check_dir(out):
        print(f"packing failed (scaffold rc {p.returncode}): {(p.stdout + p.stderr)[-400:]}; pushing one by one")
        return None
    return {"id": uuid.uuid4().hex[:10], "dir": str(out), "branch": branch, "remote": members[0].get("remote", REMOTE),
            "mode": "exclusive", "os": members[0]["os"], "group": members[0].get("group"),
            "slots": 1, "state": "waiting", "created": min(m["created"] for m in members),
            "priority": min(m.get("priority", 0) for m in members), "gpu_jobs": group_jobs(out),
            "user": members[0].get("user"), "attempts": 0, "members": [m["id"] for m in members]}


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
            t["state"], t["conclusion"] = "done", pack.get("conclusion")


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
    for _ in range(len(tickets) + 1):
        retry = False
        for tid in plan([t for t in tickets if t["id"] not in failed], max_shared):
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
                    try:
                        pushed = push_fn(pack)
                    except NotMine:
                        pushed = False
                    pack.pop("provisional", None)
                if pushed:
                    print(f"packed {', '.join(m['branch'] for m in members)} into {pack['branch']}")
                    continue
                if pack:
                    tickets.remove(pack)
                    by_id.pop(pack["id"], None)
                for m in members:
                    m["state"], m["pack_key"] = "waiting", None   # pushed one by one from here on
                    m.pop("pack_id", None)
                if persist:
                    persist(tickets)
            try:
                ok = push_fn(by_id[tid])
            except NotMine:
                ok = False   # skipped this pass, not counted against it: the next waiter goes instead
            if not ok:
                failed.add(tid)
                retry = True
        if not retry:
            break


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


def tick(max_shared: int | dict | None = None) -> None:
    with tick_lock() as mine:
        if not mine:
            return   # another session is ticking; it advances every ticket
        with locked_state() as state:
            tickets = json.loads(json.dumps(state["tickets"]))
        for t in tickets:
            if t["state"] in ("pushed", "running"):
                run = latest_run(t["branch"], t["pushed_at"])
                exclusive = t.get("mode") == "exclusive"
                cancelled = bool(run) and run.get("status") == "completed" and run.get("conclusion") == "cancelled"
                jobs = run_jobs(run["databaseId"]) if run and exclusive else None
                if exclusive and cancelled and not jobs:
                    jobs = run_jobs(run["databaseId"])   # retried through the same declared-name matching
                ran = gpu_steps_ran(run["databaseId"]) if cancelled and not exclusive else None
                apply_run(t, run, ran, jobs)
        sync_packed(tickets)
        for b in expire(tickets):
            print(f"finished orphaned ticket {b}")
        dispatch(tickets, max_shared, persist = _save)
        sync_packed(tickets)
        _save(tickets)


def _save(tickets: list[dict]) -> None:
    with locked_state() as state:
        mine_ids = {t["id"] for t in tickets}
        state["tickets"] = tickets + [t for t in state["tickets"] if t["id"] not in mine_ids]
        cutoff = time.time() - 7 * 86400
        state["tickets"] = [t for t in state["tickets"] if t["state"] != "done" or t["created"] > cutoff]


def cmd_submit(a) -> int:
    d = Path(a.dir).resolve()
    mode, osn = workflow_traits(d)
    why = check_dir(d)
    if why:
        print(f"REFUSED {a.branch}: {d}: {why}", file = sys.stderr)
        return 2
    tid = uuid.uuid4().hex[:10]
    spec, pack_key = None, None
    mf = d / "amd_ci_batch.json"
    if mf.is_file() and a.pack:
        try:
            spec = json.loads(mf.read_text(encoding = "utf-8"))
        except ValueError:
            spec = None
    group = workflow_group(d) if mode == "exclusive" else None
    scope = "workflow" if any(sc == "workflow" for _, sc in group_scopes(d)) else ("job" if group else None)
    if spec and spec.get("packable") and len(spec.get("targets") or []) == 1 and mode == "exclusive":
        pack_key = json.dumps([a.remote, group, spec.get("os"), spec.get("globals_argv") or []])
    slots = workflow_slots(d, osn)
    with locked_state() as state:
        state["tickets"].append({"id": tid, "dir": str(d), "branch": a.branch, "remote": a.remote,
                                 "mode": mode, "os": osn, "group": group, "group_scope": scope, "slots": slots,
                                 "state": "waiting", "created": time.time(),
                                 "gpu_jobs": group_jobs(d), "spec": spec, "pack_key": pack_key,
                                 "user": getpass.getuser(), "attempts": 0})
    print(f"queued {a.branch} as {tid} ({mode}, {osn}, {slots} job(s)"
          + (f", group {group}" if group else "") + (", packable" if pack_key else "") + ")")
    while True:
        tick(a.max_shared)
        with locked_state() as state:
            t = next(x for x in state["tickets"] if x["id"] == tid)
        if t["state"] == "done":
            pack = next((x for x in state["tickets"] if x["id"] == t.get("pack_id")), None)
            if pack:
                label = next((f"q{k}" for k, m in enumerate(pack.get("members") or [], 1) if m == tid), "?")
                print(f"{a.branch}: ran as target {label} of {pack['branch']}")
            print(f"{a.branch}: {t.get('conclusion')} run={t.get('run_id')}"
                  + (f" ({t['last_error']})" if t.get("conclusion") in ("push_failed", "push_refused") else ""))
            return 0 if t.get("conclusion") == "success" else 1
        if a.no_wait and t["state"] != "waiting":
            return 0
        time.sleep(POLL_S)


def cmd_status(_a) -> int:
    with locked_state() as state:
        tickets = list(state["tickets"])
    live = sorted((t for t in tickets if t["state"] != "done"),
                  key = lambda t: (t.get("priority", 0), t["created"]))
    print(f"queue dir {queue_dir()}  live {len(live)}  done (7 d) {len(tickets) - len(live)}")
    for i, t in enumerate(live):
        extra = (f" members={len(t['members'])}" if t.get("members") else "") \
            + (f" pack={t['pack_id']}" if t.get("pack_id") else "") + (f" group={t['group']}" if t.get("group") else "")
        print(f"  {i + 1:>2} {t['state']:<8} {t['mode']:<9} {t['os']:<7} {t['branch']}  "
              f"user={t['user']} jobs={t.get('slots', 1)} attempts={t.get('attempts', 0)} run={t.get('run_id')}{extra}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest = "cmd", required = True)
    s = sub.add_parser("submit")
    s.add_argument("--dir", required = True)
    s.add_argument("--branch", required = True)
    s.add_argument("--remote", default = REMOTE)
    s.add_argument("--no-wait", action = "store_true", help = "return once pushed (keeps polling while it waits its turn)")
    s.add_argument("--max-shared", type = int, default = None,
                   help = f"runner jobs in flight per OS (default {MAX_SHARED})")
    s.add_argument("--pack", action = "store_true",
                   help = "allow this single-target exclusive ticket to be folded with other --pack tickets of the "
                          "same flags into one gpu_batch branch. It then shares the FIRST target's installed "
                          "dependencies; packing happens only when every member's dir is still exactly what its "
                          "manifest scaffolds to")
    t = sub.add_parser("tick")
    t.add_argument("--max-shared", type = int, default = None)
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "submit":
        return cmd_submit(a)
    if a.cmd == "tick":
        tick(a.max_shared)
        return 0
    return cmd_status(a)


if __name__ == "__main__":
    sys.exit(main())
