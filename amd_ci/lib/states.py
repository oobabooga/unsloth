#!/usr/bin/env python3
"""Resolve the states a differential needs, as worktrees.

For a PR that is "base, head, and the merge GitHub would produce". For a merged
PR it is "the merge commit and its first parent", because a post-merge check has
no head ref to fetch and comparing against `main` would compare against a moving
target that already contains the change.

Emits a JSON map of state name to checkout path, which the differential runner
consumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eol import lf  # noqa: E402

# Byte-exact worktrees on every OS. Git for Windows defaults to core.autocrlf=true, which checked
# the PR out with CRLF on the Windows runners only: a file digest no longer matched the Linux leg's
# and a --patch written against LF files did not apply. A wheel installs LF files too, so this is
# also what users run. A repo's own .gitattributes (`eol=crlf` on a .bat) still applies.
LF_CONFIG = ["-c", "core.autocrlf=false", "-c", "core.eol=lf"]


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> str:
    p = subprocess.run(cmd, cwd = cwd, capture_output = True, text = True)
    if check and p.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{p.stderr.strip()}")
    return p.stdout.strip()


def is_network_url(repo: str) -> bool:
    return repo.startswith(("https://", "http://", "ssh://", "git://", "git@"))


def exclusive_gpu_job(env = os.environ) -> bool:
    """This job holds the exclusive GPU group: scaffold's `gpu` / `gpu_batch` jobs without --shared-gpu."""
    return str(env.get("GITHUB_JOB", "")).startswith("gpu") and env.get("AMD_CI_SHARED_GPU") != "1"


def git_mirror(repo: str, cache_root: str | None, timeout: int = 900) -> Path | None:
    """A full bare mirror of `repo` in the host cache (lib/host_cache.py's AMD_CI_CACHE_ROOT), brought up to
    date; None without a cache root or on any failure (the clone then goes to the network as before).

    The first job on a machine pays one full clone; later ones fetch only what is new and clone with
    `--reference`, so the two state checkouts read their blobs from local disk instead of lazily fetching
    them over the runner network. The mirror never collects garbage (gc.auto 0, maintenance.auto false): a
    job's clone borrows its objects through alternates, and a concurrent prune would pull them away."""
    if not cache_root or not Path(cache_root).is_dir():
        return None
    m = Path(cache_root) / "git" / (hashlib.sha256(repo.encode("utf-8")).hexdigest()[:16] + ".git")
    try:
        if not (m / "HEAD").is_file():
            if exclusive_gpu_job():
                # unsloth is a ~0.9 GB repo: its one-time full clone is made by a suites / shared job, never
                # inside the exclusive GPU lane that every other session waits on.
                print("git mirror: none yet on this machine; not creating it inside the exclusive GPU job", flush = True)
                return None
            m.parent.mkdir(parents = True, exist_ok = True)
            tmp = m.with_name(f"{m.name}.tmp-{os.getpid()}")
            shutil.rmtree(tmp, ignore_errors = True)
            p = subprocess.run(["git", "clone", "-q", "--bare", repo, str(tmp)], capture_output = True, text = True,
                               timeout = timeout)
            if p.returncode != 0:
                shutil.rmtree(tmp, ignore_errors = True)
                print(f"git mirror: first clone failed, cloning without it: {p.stderr.strip()[-200:]}", flush = True)
                return None
            for k, v in (("gc.auto", "0"), ("maintenance.auto", "false")):
                subprocess.run(["git", "-C", str(tmp), "config", k, v], capture_output = True)
            try:
                os.replace(tmp, m)
                print(f"git mirror: created {m}", flush = True)
            except OSError:                                # another job on this machine won the race: use theirs
                shutil.rmtree(tmp, ignore_errors = True)
        else:
            p = subprocess.run(["git", "-C", str(m), "fetch", "-q", "--prune", "origin", "+refs/heads/*:refs/heads/*"],
                               capture_output = True, text = True, timeout = timeout)
            # A failed fetch leaves a stale mirror, still a valid reference: the clone fetches the rest.
            print(f"git mirror: reused {m}" + ("" if p.returncode == 0 else f" (fetch failed: {p.stderr.strip()[-160:]})"),
                  flush = True)
        return m if (m / "HEAD").is_file() else None
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"git mirror: unavailable ({e.__class__.__name__}), cloning without it", flush = True)
        return None


def clone(repo: str, dest: Path, attempts: int = 3) -> Path:
    if dest.exists():
        return dest
    # blob:none keeps it small; runner networks drop long transfers (curl 18 / 56), so wipe and retry.
    # Never filter a local source: it does not honour the filter, the clone still registers it as a
    # promisor, and git 2.43 then lazy-fetches recursively from it until the host OOMs (2026-10-21).
    # A plain local clone hardlinks objects, so it is already cheap. With a host cache mirror the clone
    # borrows its objects (--reference) and needs no filter.
    mirror = git_mirror(repo, os.environ.get("AMD_CI_CACHE_ROOT")) if is_network_url(repo) else None
    how = ["--reference", str(mirror)] if mirror else (["--filter=blob:none"] if is_network_url(repo) else [])
    cmd = ["git", "clone", "-q", *LF_CONFIG] + how + [repo, str(dest)]
    for attempt in range(1, attempts + 1):
        p = subprocess.run(cmd, capture_output = True, text = True)
        if p.returncode == 0:
            return dest
        shutil.rmtree(dest, ignore_errors = True)
        if attempt == attempts:
            raise SystemExit(f"command failed after {attempts} attempts: git clone {repo}\n{p.stderr.strip()}")
        print(f"git clone attempt {attempt} failed, retrying: {p.stderr.strip()[-300:]}", flush = True)
        time.sleep(15 * attempt)
    return dest


def resolve_commit(src: Path, rev: str) -> str:
    """rev's commit sha in the clone; on a miss, one `git fetch origin <rev>` first. 12-14 (batch-22808): a clone
    borrowing a reused host mirror (refs/heads only) lacked the PATCH_BASE commit, and rev-parse failed the job."""
    p = subprocess.run(["git", "rev-parse", "--verify", "-q", f"{rev}^{{commit}}"], cwd = src, capture_output = True,
                       text = True)
    if p.returncode == 0:
        return p.stdout.strip()
    f = subprocess.run(["git", "fetch", "-q", "origin", rev], cwd = src, capture_output = True, text = True)
    print(f"{rev}: not in the clone; fetched it from origin" + ("" if f.returncode == 0 else
          f" (fetch failed: {f.stderr.strip()[-200:]})"), flush = True)
    return run(["git", "rev-parse", f"{rev}^{{commit}}"], cwd = src)


def default_branch(src: Path) -> str:
    """origin's default branch: `main` here, `master` on a llama.cpp fork."""
    ref = run(["git", "symbolic-ref", "-q", "refs/remotes/origin/HEAD"], cwd = src, check = False)
    return ref.removeprefix("refs/remotes/") if ref else "origin/main"


def open_pr_states(src: Path, pr: int) -> dict[str, str]:
    """base / head / merge for an open PR."""
    run(["git", "fetch", "-q", "origin", f"refs/pull/{pr}/head:pr{pr}-head"], cwd = src)
    # The merge ref only exists while GitHub considers the PR mergeable.
    have_merge = subprocess.run(
        ["git", "fetch", "-q", "origin", f"refs/pull/{pr}/merge:pr{pr}-merge"],
        cwd = src, capture_output = True,
    ).returncode == 0
    base = run(["git", "merge-base", default_branch(src), f"pr{pr}-head"], cwd = src)
    states = {"base": base, "head": run(["git", "rev-parse", f"pr{pr}-head"], cwd = src)}
    if have_merge:
        states["merge"] = run(["git", "rev-parse", f"pr{pr}-merge"], cwd = src)
    return states


def merged_pr_states(src: Path, pr: int) -> dict[str, str]:
    """merge commit and its first parent, for a PR already in main.

    The commit that landed #N is the one on main's first-parent line whose SUBJECT ends in `(#N)`
    (squash / rebase merge) or starts with `Merge pull request #N ` (merge commit). A message-wide
    `--grep=(#N)` also matched any later PR that mentions #N in its body, so the newest such follow-up
    won and its parent, which already contains #N, became "base" (#18825 resolved to #18967,
    2026-11-23)."""
    main = default_branch(src)
    log = run(["git", "log", "--first-parent", main, "--format=%H%x00%s"], cwd = src)
    landed = re.compile(rf"\(#{pr}\)\s*$|^Merge pull request #{pr}(?!\d)")
    hits = [h for h, _, subj in (line.partition("\0") for line in log.splitlines()) if landed.search(subj)]
    if not hits:
        # Scaffolded with --merged while the PR is still open (#22583, 12-10: both legs died here). An open
        # PR has a head ref that main does not contain: compare it the open-PR way instead of failing.
        if subprocess.run(["git", "fetch", "-q", "origin", f"refs/pull/{pr}/head:pr{pr}-head"], cwd = src,
                          capture_output = True).returncode == 0 and subprocess.run(
                ["git", "merge-base", "--is-ancestor", f"pr{pr}-head", main], cwd = src,
                capture_output = True).returncode != 0:
            print(f"#{pr} is not merged into {main}: comparing base (merge-base) vs head as for an open PR "
                  f"(--merged ignored)", flush = True)
            return {**open_pr_states(src, pr), "_unmerged": "1"}
        raise SystemExit(f"cannot find the commit that merged #{pr} on {main}'s first-parent history")
    if len(hits) > 1:
        raise SystemExit(f"#{pr} names {len(hits)} commits on {main} ({', '.join(h[:10] for h in hits)}); "
                         f"pass --patch-base / --patch to pick one")
    sha = hits[0]
    return {"base": run(["git", "rev-parse", f"{sha}^"], cwd = src), "head": sha}


def checked_patch(patch: Path, want: str | None, root: Path) -> Path:
    """The patch to apply: `patch` when its sha256 is `want` (or nothing was recorded), an LF copy
    under `root` when only a CRLF checkout changed it, else a refusal naming both digests."""
    data = patch.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if not want or got == want:
        return patch
    if hashlib.sha256(lf(data)).hexdigest() == want:
        fixed = root / "patches" / patch.name
        fixed.parent.mkdir(parents = True, exist_ok = True)
        fixed.write_bytes(lf(data))
        print(f"{patch.name}: CRLF line endings from the checkout restored to LF (sha256 now matches)")
        return fixed
    raise SystemExit(f"--patch {patch}: sha256 {got} is not the {want} scaffold.py recorded, even with "
                     f"line endings normalised; refusing to test a different change")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default = "https://github.com/unslothai/unsloth")
    ap.add_argument("--pr", type = int, required = True)
    ap.add_argument("--merged", action = "store_true",
                    help = "the PR is already in main; compare the merge commit to its parent")
    ap.add_argument("--root", required = True, type = Path)
    ap.add_argument("--out", type = Path, default = None)
    ap.add_argument("--patch-base", default = None,
                    help = "with --patch: base = this commit, head = this commit plus the patch (a change that is "
                           "not a PR yet, e.g. a fix branch's diff against main)")
    ap.add_argument("--patch", type = Path, default = None, help = "git diff to apply on --patch-base for head")
    ap.add_argument("--patch-sha256", default = None,
                    help = "sha256 scaffold.py recorded for --patch: a patch that changed in transit is refused, "
                           "and one whose only change is CRLF line endings is restored to LF")
    args = ap.parse_args()
    if bool(args.patch) != bool(args.patch_base):
        raise SystemExit("--patch and --patch-base go together")
    if args.patch and args.merged:
        raise SystemExit("--patch compares a commit with itself plus a diff; --merged does not apply")
    # git worktree add runs with cwd = the clone, so a relative root would land inside it.
    args.root = args.root.resolve()
    if args.patch:
        args.patch = checked_patch(args.patch.resolve(), args.patch_sha256, args.root)

    src = clone(args.repo, args.root / "repo")
    if args.patch:
        base_sha = resolve_commit(src, args.patch_base)
        states = {"base": base_sha, "head": base_sha}
    else:
        states = merged_pr_states(src, args.pr) if args.merged else open_pr_states(src, args.pr)
    unmerged = bool(states.pop("_unmerged", None))
    if unmerged:
        args.merged = False

    paths: dict[str, str] = {}
    for name, sha in states.items():
        wt = args.root / "states" / name
        if not wt.exists():
            run(["git", "worktree", "add", "-q", "--detach", str(wt), sha], cwd = src)
        if name == "head" and args.patch:
            run(["git", "apply", "--index", str(args.patch.resolve())], cwd = wt)
            run(["git", "-c", "user.name=amd-ci", "-c", "user.email=amd-ci@localhost", "commit", "-q", "-m",
                 f"head: {states['base'][:9]} + {args.patch.name}"], cwd = wt)
            sha = states["head"] = run(["git", "rev-parse", "HEAD"], cwd = wt)
            print(run(["git", "show", "--stat", "--format=%s", "HEAD"], cwd = wt))
        paths[name] = str(wt)
        print(f"{name:6s} {sha[:9]}  {wt}")

    doc = {"pr": args.pr, "merged": args.merged, "commits": states, "paths": paths}
    if unmerged:
        doc["merged_requested_but_open"] = True
    if args.patch:
        doc["patch"] = {"file": args.patch.name, "base": states["base"],
                        "sha256": hashlib.sha256(args.patch.read_bytes()).hexdigest()}
    if args.out:
        args.out.parent.mkdir(parents = True, exist_ok = True)
        args.out.write_text(json.dumps(doc, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
