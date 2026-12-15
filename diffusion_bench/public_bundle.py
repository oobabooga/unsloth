#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A public copy of the toolkit: nothing on GitHub may name the baseline UI, and the AMD fork / staging repos can be
public. The copy is a mechanical rewrite of diffusion_bench/: every case variant of the baseline UI's word, in every
path and every file, becomes the sentinel ``bline`` (backends/blineui.py, bline_graphs/, card key "bline", stack
"blineui", env DIFFUSION_BENCH_BLINE_*). The toolkit stays self-consistent under the rewrite; the few crossings into
the real world (an imported package, a key the server reads, a log line, a download name) restore the real spelling
at runtime through extnames.ext / norm, from $BASELINE_REPO. The copy carries a PUBLIC_BUNDLE marker and no
private_defaults.json, so it has no literal repository URL.

  python diffusion_bench/public_bundle.py write OUT_DIR            # the rewritten copy at OUT_DIR
  python diffusion_bench/public_bundle.py check DIR                # exit 1 when any path / content names it
  python diffusion_bench/public_bundle.py smoke OUT_DIR            # write, check, then run its fake-backend selftest

This file and private_defaults.json are private: they are never part of a public copy.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORD = "comfy"  # private file: the word the public copy must not contain
SENTINEL = "bline"
PRIVATE_ONLY = {"public_bundle.py", "private_defaults.json"}
SKIP_PARTS = {"__pycache__", ".pytest_cache", "outputs", ".ruff_cache"}
SKIP_SUFFIX = {".pyc", ".log", ".enc.tmp"}
_WORD_RE = re.compile(WORD, re.IGNORECASE)
_SENT_RE = re.compile(SENTINEL, re.IGNORECASE)


def _case(src: str, w: str) -> str:
    if src.isupper():
        return w.upper()
    if src[:1].isupper():
        return w[:1].upper() + w[1:]
    return w


def rewrite_text(s: str) -> str:
    """The word -> the sentinel, case preserved (exactly inverted by restore_text: the sentinel occurs nowhere in the
    private toolkit, which check_private asserts)."""
    return _WORD_RE.sub(lambda m: _case(m.group(0), SENTINEL), s)


def restore_text(s: str) -> str:
    """The sentinel -> the word: records a public run returns, read back on the private side."""
    return _SENT_RE.sub(lambda m: _case(m.group(0), WORD), s)


def source_files(root: Path = HERE) -> list:
    """The toolkit's files: tracked plus untracked-not-ignored (git), else every file; private-only files and caches
    excluded."""
    try:
        raw = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z", "--", "."], cwd = str(root),
                             capture_output = True, check = True).stdout
        rels = sorted({x.decode() for x in raw.split(b"\0") if x})
    except Exception:  # noqa: BLE001 - not a git checkout
        rels = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    out = []
    for rel in rels:
        parts = Path(rel).parts
        if rel in PRIVATE_ONLY or any(p in SKIP_PARTS for p in parts) or Path(rel).suffix in SKIP_SUFFIX:
            continue
        if (root / rel).is_file():
            out.append(rel)
    return out


def write(dst: Path, root: Path = HERE) -> Path:
    """The rewritten copy of ``root`` at ``dst`` (replaced if present); returns dst. Refuses a binary file that holds
    the word (it cannot be rewritten safely)."""
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents = True)
    for rel in source_files(root):
        data = (root / rel).read_bytes()
        target = dst / rewrite_text(rel)
        target.parent.mkdir(parents = True, exist_ok = True)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            if _WORD_RE.search(data.decode("latin-1")):
                raise SystemExit(f"public bundle: binary file {rel} holds the word; cannot rewrite it")
            target.write_bytes(data)
            continue
        target.write_text(rewrite_text(text), encoding = "utf-8")
        if os.access(root / rel, os.X_OK):
            target.chmod(0o755)
    (dst / "PUBLIC_BUNDLE").write_text("public copy written by public_bundle.py: see extnames.py\n")
    return dst


def scrub_file(path: Path) -> None:
    """Rewrite one generated file in place (a spec / plan slice written beside the copy)."""
    path = Path(path)
    path.write_text(rewrite_text(path.read_text(encoding = "utf-8")), encoding = "utf-8")


def problems(root: Path) -> list:
    """Every path and every file under ``root`` that holds the word, any case (empty = fine to push publicly)."""
    out = []
    root = Path(root)
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if ".git" in p.relative_to(root).parts:
            continue
        if _WORD_RE.search(rel):
            out.append(f"path: {rel}")
        if p.is_file() and not p.is_symlink():
            text = p.read_bytes().decode("latin-1")
            for i, line in enumerate(text.splitlines(), 1):
                if _WORD_RE.search(line):
                    out.append(f"{rel}:{i}: {line.strip()[:100]}")
                    break
    return out


def check_private(root: Path = HERE) -> list:
    """The sentinel must not occur in the private toolkit, or the rewrite would not invert."""
    bad = []
    for rel in source_files(root):
        try:
            if _SENT_RE.search((root / rel).read_text(encoding = "utf-8")) and rel != "extnames.py":
                bad.append(rel)
        except UnicodeDecodeError:
            pass
    return bad


def smoke(dst: Path) -> int:
    """Write the copy, check it, run its fake-backend selftest from inside it (BASELINE_REPO from the private side)."""
    write(dst)
    bad = problems(dst)
    if bad:
        print("public bundle names the baseline UI:", *bad[:20], sep = "\n  ")
        return 1
    sys.path.insert(0, str(HERE))
    import extnames  # noqa: PLC0415

    env = {**os.environ, "BASELINE_REPO": extnames.baseline_repo(True)}
    r = subprocess.run([sys.executable, str(dst / "selftest.py")], env = env, capture_output = True, text = True)
    print(r.stdout[-3000:] + r.stderr[-3000:])
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices = ("write", "check", "smoke"))
    ap.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "write":
        print(write(Path(a.dir)))
        return 0
    if a.cmd == "check":
        bad = problems(Path(a.dir))
        print("\n".join(bad) or "clean")
        return 1 if bad else 0
    return smoke(Path(a.dir))


if __name__ == "__main__":
    raise SystemExit(main())
