#!/usr/bin/env python3
"""A per-machine install cache that outlives the job, on the AMD runners (Linux and Windows).

What persists there (job logs, 2026-12-11):
  Linux    $HOME (/home/ephemeral) starts empty every job ("runner cache at job start: ... absent" on every
           machine checked) and $RUNNER_TEMP (/mnt/scratch/actions-runner-01/_work/_temp) is wiped, so the old
           `UV_CACHE_DIR=$HOME/.cache/uv` cached nothing. /mnt/scratch itself is a 1.7T disk, 68-82% full, that
           does persist (it holds /mnt/scratch/toolchain), but which paths on it a job may write and keep is not
           proven yet: the root is DISCOVERED here, never assumed.
  Windows  the runner user's profile persists: %LOCALAPPDATA%\\pip\\Cache was "present" at job start on all 9
           machines of run 48905744714, and C: carries 1.1-1.3 TB of earlier state.
  actions/cache is no substitute: a run restores only caches of its own branch or the default branch, every
           amd-ci-* branch is new, and the fork's 10 GB cache budget is already 9 GB full of its own CI.

Subcommands
  root        pick the cache root: the first candidate that a previous job already initialised (its MARKER
              proves it persisted), else the first writable one with room. Every writable candidate gets a
              tiny MARKER, so a path that persists is found by the jobs that follow even when an earlier
              candidate wins today. Prints KEY=VALUE lines (the preambles export them) and, with
              --github-env, appends them to $GITHUB_ENV: AMD_CI_CACHE_ROOT, AMD_CI_CACHE_STATE
              (reused | created | unavailable), and with AMD_CI_CACHE_INSTALL=1 also UV_CACHE_DIR,
              PIP_CACHE_DIR, UV_LINK_MODE.
  torch-venv  a job venv holding ROCm torch, cloned from a pre-built venv in the root keyed on (interpreter,
              index, torch spec, lock hash). The first job on a machine builds it (two passes: the torch
              packages from AMD's index alone with --no-deps, then their plain dependencies under the pin),
              in a temp dir renamed into place under a lock; later jobs hardlink its site-packages into a
              fresh `venv --without-pip`, seconds instead of minutes. A cached venv whose files changed
              (size or mtime: a hardlinked file edited in place) is rebuilt. With no root, or on any cache
              error, the venv is built in place exactly as before: the cache never fails a job.

Install caches (uv / pip) are OFF by default since the 12-12 scan: install.sh took 35-38 s with a reused
root against 34-37 s with none (the runners' uv index is a local PyPI mirror), and a cold root cost 67-76 s,
paid once per machine and root. `root` still picks and reports the root (torch-venv needs it) but exports
UV_CACHE_DIR / PIP_CACHE_DIR / UV_LINK_MODE only with AMD_CI_CACHE_INSTALL=1. The templates time install.sh's
phases (lib/phase_time.py), so the next scan can tell whether turning it back on pays.

Never cached: anything holding a credential. An index URL with user:password@ in it (or any *_INDEX_URL /
UV_INDEX* variable that has one) turns the cache off for the job, so no token lands in a shared dir.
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

SCHEMA = 1
MIN_FREE_GIB = float(os.environ.get("AMD_CI_CACHE_MIN_FREE_GIB", "60"))
VENV_KEEP = int(os.environ.get("AMD_CI_CACHE_VENV_KEEP", "4"))
LOCK_STALE_S = 45 * 60
LOCK_WAIT_S = 20 * 60
MARKER = "MARKER.json"
_CRED = re.compile(r"://[^/@\s]+:[^/@\s]*@")
INDEX_VARS = ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_INDEX",
              "UV_DEFAULT_INDEX")


def log(msg: str) -> None:
    print(f"host cache: {msg}", file = sys.stderr, flush = True)


def _is_windows(env) -> bool:
    return env.get("AMD_CI_CACHE_OS", os.name) in ("nt", "windows")


def _under(p: Path, parent: str | None) -> bool:
    if not parent:
        return False
    try:
        Path(os.path.abspath(p)).relative_to(os.path.abspath(parent))
        return True
    except ValueError:
        return False


def candidates(env) -> list[Path]:
    """Persistent-cache candidates, best first. Anything under the per-job dirs is dropped: they are wiped."""
    out: list[Path] = []
    if env.get("AMD_CI_CACHE_ROOT_PIN"):
        out.append(Path(env["AMD_CI_CACHE_ROOT_PIN"]))
    fixed = env.get("AMD_CI_CACHE_NO_DEFAULTS") != "1"         # the selftest keeps off this host's real paths
    if fixed and _is_windows(env):
        if env.get("LOCALAPPDATA"):
            out.append(Path(env["LOCALAPPDATA"]) / "amd_ci_cache")
        out.append(Path("C:/amd_ci_cache"))
    elif fixed:
        out.append(Path("/mnt/scratch/amd_ci_cache"))
    temp = env.get("RUNNER_TEMP")
    if temp and Path(temp).parent.name == "_work":
        out.append(Path(temp).parent.parent / "amd_ci_cache")          # beside _work, in the runner's own root
    if env.get("RUNNER_TOOL_CACHE"):
        out.append(Path(env["RUNNER_TOOL_CACHE"]) / "amd_ci_cache")
    if fixed and not _is_windows(env):
        out.append(Path("/var/tmp/amd_ci_cache"))
    seen, keep = set(), []
    for c in out:
        key = os.path.normcase(os.path.abspath(c))
        if key in seen or any(_under(c, env.get(k)) for k in ("RUNNER_TEMP", "GITHUB_WORKSPACE", "AMD_CI_WORK")):
            continue
        seen.add(key)
        keep.append(c)
    return keep


def credential_vars(env) -> list[str]:
    return [k for k in INDEX_VARS if _CRED.search(str(env.get(k) or ""))]


def _read_marker(root: Path) -> dict | None:
    try:
        m = json.loads((root / MARKER).read_text(encoding = "utf-8"))
        return m if isinstance(m, dict) and m.get("schema") == SCHEMA else None
    except (OSError, ValueError):
        return None


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent = 1), encoding = "utf-8")
    os.replace(tmp, path)


def _free_gib(p: Path) -> float:
    try:
        return shutil.disk_usage(p).free / 2**30
    except OSError:
        return 0.0


def _touch_marker(root: Path, env, prev: dict | None) -> dict:
    now = time.time()
    m = dict(prev) if prev else {"schema": SCHEMA, "created": now, "created_run": env.get("GITHUB_RUN_ID", ""),
                                 "created_by": env.get("RUNNER_NAME", "")}
    m.update(uses = int(m.get("uses", 0)) + 1, last = now, last_run = env.get("GITHUB_RUN_ID", ""),
             last_by = env.get("RUNNER_NAME", ""))
    _write_json(root / MARKER, m)
    return m


def _probe(c: Path) -> str | None:
    """Why `c` cannot hold the cache, else None (creating it when its parent exists)."""
    try:
        if not c.is_dir():
            if not c.parent.is_dir():
                return "no parent dir"
            c.mkdir()
        t = c / f".w{os.getpid()}"
        t.write_text("x", encoding = "utf-8")
        t.unlink()
    except OSError as e:
        return f"not writable ({e.__class__.__name__})"
    if _free_gib(c) < MIN_FREE_GIB:
        return f"{_free_gib(c):.0f} GiB free < {MIN_FREE_GIB:g}"
    return None


def _populated(d: Path) -> bool:
    try:
        return d.is_dir() and next(d.iterdir(), None) is not None
    except OSError:
        return False


def _same_device(a: Path, b: str | None) -> bool:
    try:
        return bool(b) and os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def prune_venvs(root: Path, keep: int = VENV_KEEP) -> list[str]:
    """Least recently used pre-built venvs beyond `keep`, and stale temp builds, removed."""
    vdir = root / "venvs"
    if not vdir.is_dir():
        return []
    gone = []
    for p in vdir.iterdir():
        if (".tmp-" in p.name or ".trash-" in p.name) and time.time() - p.stat().st_mtime > LOCK_STALE_S:
            shutil.rmtree(p, ignore_errors = True)
            gone.append(p.name)
    ready = sorted((p for p in vdir.iterdir() if (p / "READY.json").is_file()),
                   key = lambda p: (p / "READY.json").stat().st_mtime, reverse = True)
    for p in ready[keep:]:
        shutil.rmtree(p, ignore_errors = True)
        gone.append(p.name)
    return gone


def choose_root(env) -> tuple[dict, list[str]]:
    """(KEY=VALUE exports, report lines). Never raises: a cache problem turns the cache off, nothing else."""
    report: list[str] = []
    off = {"AMD_CI_CACHE_ROOT": "", "AMD_CI_CACHE_STATE": "unavailable"}
    creds = credential_vars(env)
    if creds:
        return off, [f"unavailable: {', '.join(creds)} carries a credential; nothing is cached this job"]
    t0 = time.monotonic()
    usable: list[tuple[Path, dict | None]] = []
    for c in candidates(env):
        why = _probe(c)
        if why:
            report.append(f"candidate {c}: {why}")
            continue
        prev = _read_marker(c)
        try:
            _touch_marker(c, env, prev)
        except OSError as e:
            report.append(f"candidate {c}: marker not writable ({e.__class__.__name__})")
            continue
        report.append(f"candidate {c}: " + (f"REUSED (first used {time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(prev['created']))}"
                                            f" by run {prev.get('created_run') or '?'}, {prev.get('uses', 0)} job(s) before this)"
                                            if prev else "created now (first job here, or this path does not persist)"))
        usable.append((c, prev))
    if not usable:
        return off, report + ["unavailable: no writable candidate with room; installs download as before"]
    root, prev = next(((c, p) for c, p in usable if p), usable[0])
    pruned = prune_venvs(root)
    if pruned:
        report.append(f"pruned {len(pruned)} old venv(s) in {root}")
    state = "reused" if prev else "created"
    if env.get("AMD_CI_CACHE_INSTALL", "") != "1":
        exports = {"AMD_CI_CACHE_ROOT": str(root), "AMD_CI_CACHE_STATE": state}
        report.append(f"using {root} ({state}, {_free_gib(root):.0f} GiB free) for pre-built torch venvs only; uv / pip "
                      f"caches stay the job's own (AMD_CI_CACHE_INSTALL=1 to use the root); chosen in "
                      f"{time.monotonic() - t0:.1f} s")
        return exports, report
    uv, pip = root / "uv", root / "pip"
    if _is_windows(env) and env.get("LOCALAPPDATA"):
        # The tools' own default caches already persist in the profile and are warm: keep using them.
        la = Path(env["LOCALAPPDATA"])
        uv = la / "uv" / "cache" if _populated(la / "uv" / "cache") else uv
        pip = la / "pip" / "Cache" if _populated(la / "pip" / "Cache") else pip
    for d in (uv, pip):
        d.mkdir(parents = True, exist_ok = True)
    exports = {"AMD_CI_CACHE_ROOT": str(root), "AMD_CI_CACHE_STATE": "reused" if prev else "created",
               "UV_CACHE_DIR": str(uv), "PIP_CACHE_DIR": str(pip),
               # hardlinks need one filesystem; across two, uv would warn and copy anyway
               "UV_LINK_MODE": "hardlink" if _same_device(uv, env.get("RUNNER_TEMP")) else "copy"}
    report.append(f"using {root} ({exports['AMD_CI_CACHE_STATE']}, {_free_gib(root):.0f} GiB free); "
                  f"uv {uv}, pip {pip}, link mode {exports['UV_LINK_MODE']}; chosen in {time.monotonic() - t0:.1f} s")
    return exports, report


def cmd_root(a) -> int:
    exports, report = choose_root(os.environ)
    for line in report:
        log(line)
    for k, v in exports.items():
        print(f"{k}={v}")
    if a.github_env and os.environ.get("GITHUB_ENV"):
        with open(os.environ["GITHUB_ENV"], "a", encoding = "utf-8") as f:
            for k, v in exports.items():
                f.write(f"{k}={v}\n")
    return 0


# ---------------------------------------------------------------- pre-built torch venvs


class Lock:
    """An O_EXCL lock file; one older than LOCK_STALE_S (a killed job) is broken."""

    def __init__(self, path: Path, wait_s: float = LOCK_WAIT_S):
        self.path, self.wait_s, self.held = path, wait_s, False

    def __enter__(self):
        deadline = time.time() + self.wait_s
        while True:
            try:
                with open(self.path, "x", encoding = "utf-8") as fh:      # "x": O_CREAT | O_EXCL
                    fh.write(f"{os.getpid()} {time.time():.0f}\n")
                self.held = True
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > LOCK_STALE_S:
                        self.path.unlink()
                        continue
                except OSError:
                    continue
            if time.time() >= deadline:
                return self
            time.sleep(5)

    def __exit__(self, *exc):
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass


def venv_python(d: Path) -> Path:
    return d / "Scripts" / "python.exe" if os.name == "nt" else d / "bin" / "python"


def site_packages(d: Path) -> Path:
    if os.name == "nt":
        return d / "Lib" / "site-packages"
    found = sorted((d / "lib").glob("python3*/site-packages"))
    if not found:
        raise FileNotFoundError(f"no site-packages under {d}")
    return found[0]


def interpreter_id(python: str) -> str:
    code = "import sys, platform; print(sys.version, sys.platform, platform.machine(), sys.base_prefix)"
    return subprocess.run([python, "-c", code], capture_output = True, text = True, check = True).stdout.strip()


def venv_key(python_id: str, index: str, extra: str, spec: str, lock_hash: str, day: str) -> str:
    """Pinned specs (all `==`) key on themselves; so does an unpinned spec with a --lock (the lock's hash fixes
    what resolves, so an unchanged lock never re-resolves); an unpinned spec without one also on the UTC day,
    so a new torch on the index reaches the cache within a day."""
    pinned = all("==" in s for s in spec.split()) or bool(lock_hash)
    blob = json.dumps([SCHEMA, python_id, index, extra, sorted(spec.split()), lock_hash, "" if pinned else day])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def tree_digest(sp: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    for dirpath, dirs, files in os.walk(sp):
        dirs.sort()
        for f in sorted(files):
            p = Path(dirpath, f)
            st = p.stat()
            h.update(f"{p.relative_to(sp).as_posix()}\0{st.st_size}\0{st.st_mtime_ns}\n".encode("utf-8"))
            n += 1
    return h.hexdigest(), n


def run(cmd: list[str], env = None) -> None:
    p = subprocess.run(cmd, env = env)
    if p.returncode != 0:
        raise RuntimeError(f"exit {p.returncode}: {' '.join(cmd)[:300]}")


def build(python: str, dest: Path, index: str, extra: str, spec: list[str]) -> None:
    """The two-pass ROCm torch install the templates did inline, into a fresh venv at `dest`."""
    run([python, "-m", "venv", str(dest)])
    py = str(venv_python(dest))
    run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    # Pass 1: the torch packages from AMD's index ONLY (no pip.conf extra index, --no-deps): PyPI's CUDA
    # torch can never win. Pass 2: their plain dependencies, PyPI allowed, under the pin.
    run([py, "-m", "pip", "install", "-q", "--no-deps", "--index-url", index, *spec],
        env = {**os.environ, "PIP_CONFIG_FILE": os.devnull})
    pins = dest / "torch_pins.txt"
    run([py, str(Path(__file__).with_name("constraints.py")), "--out", str(pins)])
    run([py, "-m", "pip", "install", "-q", "--index-url", index, *(["--extra-index-url", extra] if extra else []),
         "-c", str(pins), *spec])


def clone(cached: Path, dest: Path, python: str) -> tuple[int, int]:
    """A fresh `venv --without-pip` at `dest` with the cached site-packages hardlinked in (copied where a link
    fails). Only site-packages: console scripts carry the cached venv's absolute path, so the job uses `-m`."""
    run([python, "-m", "venv", "--without-pip", str(dest)])
    src, dst = site_packages(cached), site_packages(dest)
    linked = copied = 0
    for dirpath, _dirs, files in os.walk(src):
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents = True, exist_ok = True)
        for f in files:
            s, d = Path(dirpath, f), dst / rel / f
            try:
                os.link(s, d)
                linked += 1
            except OSError:
                shutil.copy2(s, d)
                copied += 1
    return linked, copied


def cached_ok(cached: Path) -> bool:
    try:
        ready = json.loads((cached / "READY.json").read_text(encoding = "utf-8"))
        return tree_digest(site_packages(cached))[0] == ready.get("digest")
    except (OSError, ValueError, FileNotFoundError):
        return False


def torch_venv(a, env = os.environ) -> str:
    """Make a.dest; returns how ("hit", "built", "uncached"). Falls back to an in-place build on any cache error."""
    dest, spec = Path(a.dest), a.spec.split()
    root = env.get("AMD_CI_CACHE_ROOT") or ""
    if not root or not Path(root).is_dir():
        log("torch venv: no persistent cache root this job; building in place")
        t0 = time.time()
        build(a.python, dest, a.index, a.extra_index, spec)
        log(f"torch venv: built in place in {time.time() - t0:.1f} s")
        return "uncached"
    try:
        lock_hash = hashlib.sha256(Path(a.lock).read_bytes()).hexdigest() if a.lock else ""
        key = venv_key(interpreter_id(a.python), a.index, a.extra_index, a.spec, lock_hash,
                       time.strftime("%Y-%m-%d", time.gmtime()))
        vdir = Path(root) / "venvs"
        vdir.mkdir(parents = True, exist_ok = True)
        cached = vdir / key
        how = "hit"
        if not cached_ok(cached):
            with Lock(vdir / f"{key}.lock", wait_s = LOCK_WAIT_S) as lk:
                if not lk.held:
                    raise RuntimeError("another job has held the build lock for too long")
                if not cached_ok(cached):
                    how = "built"
                    t0 = time.time()
                    tmp = vdir / f"{key}.tmp-{os.getpid()}"
                    shutil.rmtree(tmp, ignore_errors = True)
                    build(a.python, tmp, a.index, a.extra_index, spec)
                    digest, n = tree_digest(site_packages(tmp))
                    if cached.exists():
                        trash = vdir / f"{key}.trash-{os.getpid()}"
                        os.replace(cached, trash)
                        shutil.rmtree(trash, ignore_errors = True)
                    os.replace(tmp, cached)
                    _write_json(cached / "READY.json", {"digest": digest, "files": n, "spec": a.spec,
                                                        "index": a.index, "built": time.time(),
                                                        "build_s": round(time.time() - t0)})
        t0 = time.time()
        linked, copied = clone(cached, dest, a.python)
        os.utime(cached / "READY.json")       # LRU stamp for prune_venvs
        log(f"torch venv: cache {how} {key} ({linked} hardlinked, {copied} copied, clone {time.time() - t0:.1f} s"
            + (f", build {json.loads((cached / 'READY.json').read_text(encoding = 'utf-8')).get('build_s')} s"
               if how == "built" else "") + ")")
        return how
    except Exception as e:  # noqa: BLE001 - the cache must never be why a job fails
        log(f"torch venv: cache error ({e}); building in place")
        shutil.rmtree(dest, ignore_errors = True)
        build(a.python, dest, a.index, a.extra_index, spec)
        return "uncached"


def cmd_torch_venv(a) -> int:
    torch_venv(a)
    if a.pins_out:
        run([str(venv_python(Path(a.dest))), str(Path(__file__).with_name("constraints.py")), "--out", a.pins_out])
    return 0


def main(argv = None) -> int:
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    sub = ap.add_subparsers(dest = "cmd", required = True)
    r = sub.add_parser("root", help = "pick the persistent cache root and export it")
    r.add_argument("--github-env", action = "store_true")
    t = sub.add_parser("torch-venv", help = "a job venv with ROCm torch, from the pre-built cache")
    t.add_argument("--python", required = True, help = "base interpreter the venv is made from")
    t.add_argument("--dest", required = True)
    t.add_argument("--index", required = True, help = "AMD's ROCm wheel index (the torch packages come only from it)")
    t.add_argument("--extra-index", default = "", help = "index for torch's plain dependencies (PyPI)")
    t.add_argument("--spec", required = True, help = "space separated, e.g. 'torch torchvision'")
    t.add_argument("--lock", default = None, help = "a lock / constraints file whose hash joins the key")
    t.add_argument("--pins-out", default = None, help = "write the venv's torch family pins here (constraints.py)")
    a = ap.parse_args(argv)
    return cmd_root(a) if a.cmd == "root" else cmd_torch_venv(a)


if __name__ == "__main__":
    sys.exit(main())
